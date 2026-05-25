import logging

import torch.distributed as dist


def setup_logging(
    save_dir: str, filename: str = "log.log", log_level: str | int = logging.INFO
) -> None:
    if dist.is_initialized() and not dist.get_rank() == 0:
        log_level = logging.CRITICAL + 1
    else:
        logging.basicConfig(
            datefmt="%Y-%m-%d %H:%M:%S",
            format="[%(asctime)s][%(module)s][%(levelname)s] %(message)s",
            level=log_level,
            handlers=[
                logging.FileHandler(f"{save_dir}/{filename}"),
                logging.StreamHandler(),
            ],
        )
    logging.getLogger("lightning.pytorch").setLevel(log_level)
