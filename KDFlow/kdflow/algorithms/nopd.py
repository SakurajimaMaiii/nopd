import torch

from kdflow.algorithms import register_algorithm
from kdflow.algorithms.vanilla_kd import VanillaKD


@register_algorithm("nopd")
class NOPD(VanillaKD):
    def __init__(self, strategy, student_model, teacher_lm_head, **kwargs):
        if teacher_lm_head is None:
            raise ValueError("NOPD requires the same checkpoint for the student and teacher.")
        super().__init__(
            strategy=strategy,
            student_model=student_model,
            teacher_lm_head=teacher_lm_head,
            **kwargs,
        )

    def training_step(self, micro_batch):
        teacher_hiddens = micro_batch.get("teacher_hiddens")
        if torch.is_tensor(teacher_hiddens):
            micro_batch = {
                **micro_batch,
                "teacher_hiddens": teacher_hiddens.detach(),
            }
        elif isinstance(teacher_hiddens, list):
            micro_batch = {
                **micro_batch,
                "teacher_hiddens": [
                    hidden.detach() if torch.is_tensor(hidden) else hidden
                    for hidden in teacher_hiddens
                ],
            }
        return super().training_step(micro_batch)
