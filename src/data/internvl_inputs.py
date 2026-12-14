"""Build a frame prompt and answer-only labels with InternVL's conversation template."""

import torch


class InternVLInputs:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.context_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        self.stop_id = tokenizer.convert_tokens_to_ids(model.conv_template.sep.strip())

    def build_prompt(self, row, frames):
        placeholders = "<img>" + "<IMG_CONTEXT>" * self.model.num_image_token + "</img>"
        video_prefix = "".join(f"Frame{i + 1}: {placeholders}\n" for i in range(frames))
        template = self.model.conv_template.copy()
        template.system_message = self.model.system_message
        template.append_message(template.roles[0], video_prefix + row["question"])
        template.append_message(template.roles[1], None)
        return template.get_prompt()

    def encode_qa(self, row, frames):
        prompt = self.tokenizer.encode(self.build_prompt(row, frames), add_special_tokens=False)
        answer = self.tokenizer.encode(row["answer"], add_special_tokens=False)
        target = answer + [self.stop_id]
        return (
            torch.tensor(prompt + target, dtype=torch.long),
            torch.tensor([-100] * len(prompt) + target, dtype=torch.long),
        )
