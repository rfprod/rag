"""
This file is not intended to be used on its own.
It is only used with a tritonserver docker container.
"""

import numpy as np
import torch
import triton_python_backend_utils as pb_utils
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "/weights/qwen3-skills-0.6b-merged"
MAX_NEW_TOKENS = 256


class TritonPythonModel:
    def initialize(self, args):
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH, local_files_only=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            local_files_only=True,
            torch_dtype=torch.float32,
        )
        self.model.eval()

    def execute(self, requests):
        responses = []
        for request in requests:
            in_tensor = pb_utils.get_input_tensor_by_name(request, "text_input")
            prompt = in_tensor.as_numpy()[0].decode("utf-8")

            messages = [{"role": "user", "content": prompt}]
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = self.tokenizer(text, return_tensors="pt")

            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                )

            new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
            reply = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

            out = pb_utils.Tensor(
                "text_output",
                np.array([reply.encode("utf-8")], dtype=np.object_),
            )
            responses.append(pb_utils.InferenceResponse(output_tensors=[out]))
        return responses

    def finalize(self):
        pass
