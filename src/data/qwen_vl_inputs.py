"""Format sampled frames as Qwen image turns with answer-only supervision."""

import torch


class QwenVLInputs:
    def __init__(self, processor, context_id):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.context_id = context_id
        self.stop_id = self.tokenizer.eos_token_id
        self.merge_size = processor.image_processor.merge_size

    def prompt_ids(self, question, frames):
        content = []
        for index in range(frames):
            content.extend([
                {"type": "text", "text": f"Frame{index + 1}: "},
                {"type": "image"},
                {"type": "text", "text": "\n"},
            ])
        content.append({"type": "text", "text": question})
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        return self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids[0]

    def encode_qa(self, row, frames):
        prompt = self.prompt_ids(row["question"], frames)
        answer = self.tokenizer.encode(row["answer"], add_special_tokens=False)
        target = torch.tensor(answer + [self.stop_id], dtype=torch.long)
        return torch.cat((prompt, target)), torch.cat((torch.full_like(prompt, -100), target))

    def token_repeats(self, ids, grid):
        # The trainer tokenizes QA before loading video. Expand each placeholder once
        # the processor has supplied the actual (possibly rectangular) patch grid.
        repeats = torch.ones_like(ids)
        repeats[ids == self.context_id] = grid.prod(dim=-1).to(ids.device) // self.merge_size**2
        return repeats
