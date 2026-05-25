import lightning as L

from diabml.models.registry_model import EhrModelForExtract
from diabml.utils.typing import TrajectoryBatch


class LitForExtract(L.LightningModule):
    def __init__(
        self,
        model: EhrModelForExtract,
    ) -> None:
        super().__init__()
        self.model = model

    def predict_step(self, batch: TrajectoryBatch, batch_idx, dataloader_idx=0):
        output = self.model(
            codes=batch["code"],
            lab_values=batch["lab_values"],
            timestamps=batch["time_to_end"],
            ages=batch["age_years"],
            attention_mask=batch.get("attention_mask"),
        )

        return (
            output,
            batch["pid"],
            batch["code"].detach().cpu(),
            batch["lab_values"].detach().cpu(),
        )
