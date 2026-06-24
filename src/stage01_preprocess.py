from __future__ import annotations

from dataclasses import dataclass

from src.config import StackConfig
from src.utils import discover_rgb_files, read_single_band, save_stage_arrays_as_tiffs, stack_rgb, validate_compatibility


@dataclass
class Preprocess:
    config: StackConfig

    def run(self, context: dict) -> dict:
        t1_folder = context["t1_folder"]
        t2_folder = context["t2_folder"]

        t1_files = discover_rgb_files(
            t1_folder,
            self.config.red_keywords,
            self.config.green_keywords,
            self.config.blue_keywords,
        )
        t2_files = discover_rgb_files(
            t2_folder,
            self.config.red_keywords,
            self.config.green_keywords,
            self.config.blue_keywords,
        )

        t1_red, p_t1_red = read_single_band(t1_files["red"])
        t1_green, p_t1_green = read_single_band(t1_files["green"])
        t1_blue, p_t1_blue = read_single_band(t1_files["blue"])

        t2_red, p_t2_red = read_single_band(t2_files["red"])
        t2_green, p_t2_green = read_single_band(t2_files["green"])
        t2_blue, p_t2_blue = read_single_band(t2_files["blue"])

        validate_compatibility(
            [p_t1_red, p_t1_green, p_t1_blue, p_t2_red, p_t2_green, p_t2_blue],
            [
                str(t1_files["red"]),
                str(t1_files["green"]),
                str(t1_files["blue"]),
                str(t2_files["red"]),
                str(t2_files["green"]),
                str(t2_files["blue"]),
            ],
        )

        context["t1_rgb"] = stack_rgb(t1_red, t1_green, t1_blue)
        context["t2_rgb"] = stack_rgb(t2_red, t2_green, t2_blue)
        context["raster_profile"] = p_t1_red
        context["band_file_map"] = {"t1": t1_files, "t2": t2_files}

        save_stage_arrays_as_tiffs(context, 1, "preprocess", ("t1_rgb", "t2_rgb"))

        return context
