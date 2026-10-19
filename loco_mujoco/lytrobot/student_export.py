"""Export the recurrent student actor with an explicit GRU state interface."""
import json

import numpy as np


def write_student_onnx(path, arrays, config, contract, actor_indices):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    nodes, initializers = [], []
    for name, value in arrays.items():
        initializers.append(numpy_helper.from_array(np.asarray(value, dtype=np.float32), name))
    def node(op, inputs, output, **kwargs):
        outputs = output if isinstance(output, list) else [output]
        nodes.append(helper.make_node(op, inputs, outputs, **kwargs))
    node("MatMul", ["observations", "gru_weight_ih"], "input_product")
    node("Add", ["input_product", "gru_bias_ih"], "input_gates")
    node("MatMul", ["hidden_state", "gru_weight_hh"], "hidden_product")
    node("Add", ["hidden_product", "gru_bias_hh"], "hidden_gates")
    node("Split", ["input_gates"], ["ir", "iz", "candidate_input"], axis=1)
    node("Split", ["hidden_gates"], ["hr", "hz", "candidate_hidden"], axis=1)
    node("Add", ["ir", "hr"], "reset_logits")
    node("Sigmoid", ["reset_logits"], "reset")
    node("Add", ["iz", "hz"], "update_logits")
    node("Sigmoid", ["update_logits"], "update")
    node("Mul", ["reset", "candidate_hidden"], "reset_candidate")
    node("Add", ["candidate_input", "reset_candidate"], "candidate_logits")
    node("Tanh", ["candidate_logits"], "candidate")
    node("Sub", ["hidden_state", "candidate"], "hidden_delta")
    node("Mul", ["update", "hidden_delta"], "retained_hidden")
    node("Add", ["candidate", "retained_hidden"], "next_hidden_state")
    current = "next_hidden_state"
    count = sum(key.startswith("kernel_") for key in arrays)
    for index in range(count):
        node("MatMul", [current, f"kernel_{index}"], f"product_{index}")
        node("Add", [f"product_{index}", f"bias_{index}"], f"linear_{index}")
        current = "actions" if index+1 == count else f"elu_{index}"
        node("Tanh" if index+1 == count else "Elu", [f"linear_{index}"], current)
    hidden_dim = arrays["gru_weight_hh"].shape[0]
    graph = helper.make_graph(nodes, "LYTRecurrentStudent",
        [helper.make_tensor_value_info("observations", TensorProto.FLOAT, ["batch", arrays["gru_weight_ih"].shape[0]]),
         helper.make_tensor_value_info("hidden_state", TensorProto.FLOAT, ["batch", hidden_dim])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, ["batch", arrays[f"bias_{count-1}"].size]),
         helper.make_tensor_value_info("next_hidden_state", TensorProto.FLOAT, ["batch", hidden_dim])], initializers)
    model = helper.make_model(graph, producer_name="loco-mujoco", opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    helper.set_model_props(model, {"config": json.dumps(config), "actor_indices": json.dumps(actor_indices),
                                  "observation_contract": json.dumps(contract),
                                  "input": "six causal sensor frames and explicit GRU state; zero state at episode start",
                                  "output": "normalized tendon actions and next GRU state"})
    onnx.checker.check_model(model)
    onnx.save_model(model, path)
