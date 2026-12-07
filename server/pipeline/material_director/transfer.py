"""Image-reference restyling (the Material Director's `transfer`, and `share`'s grown repeat).

FLUX.1-dev image-to-image from the texture as it stands, with FLUX.1-Redux's image tokens
of a reference crop of the photograph appended to the text prompt: the model is shown the
part of the photograph the surface must look like. The same arrangement the species atlas uses
for a photographed flower head (pipeline/species/atlas.py).

Tried on textures and OFF by default (Urban Riverbank's reference_scale: 0): Redux carries what
is in the reference, not only how it looks. A river view as reference painted tour boats and
towers into paving; a sculpted frieze as reference carved reliefs into a plain wall; a rock face
gave an abstract map. A transfer therefore takes the agent's material words into the repaint's
prompt and the reference crop's colour afterwards (pipeline/urban/materials.py); a style-only
image reference needs a model this repository does not have yet. Models (already in the Hugging Face cache; listed in
MODEL_NAMES for `main.py download`): black-forest-labs/FLUX.1-dev and
black-forest-labs/FLUX.1-Redux-dev.
"""
from __future__ import annotations

from typing import Any, Optional

from PIL import Image

REDUX_MODEL_ID = "black-forest-labs/FLUX.1-Redux-dev"
MODEL_NAMES = [REDUX_MODEL_ID]


def reference_square(crop: Image.Image, px: int = 384) -> Image.Image:
    """The reference as the encoder sees it: its middle square. (Mirroring a strip out to a
    square came back from the model as a kaleidoscope.)"""
    crop = crop.convert("RGB")
    w, h = crop.size
    s = min(w, h)
    crop = crop.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return crop.resize((px, px), Image.LANCZOS)


class ReduxReference:
    """The Redux image encoder beside an already loaded FLUX pipeline."""

    def __init__(self, device, torch_dtype: Any):
        self.device = device
        self.torch_dtype = torch_dtype
        self._parts = None

    def _encoder(self):
        if self._parts is None:
            from diffusers.pipelines.flux.modeling_flux import ReduxImageEncoder
            from transformers import SiglipImageProcessor, SiglipVisionModel
            processor = SiglipImageProcessor.from_pretrained(REDUX_MODEL_ID, subfolder="feature_extractor")
            vision = SiglipVisionModel.from_pretrained(REDUX_MODEL_ID, subfolder="image_encoder",
                                                       torch_dtype=self.torch_dtype).to(self.device)
            embedder = ReduxImageEncoder.from_pretrained(REDUX_MODEL_ID, subfolder="image_embedder",
                                                         torch_dtype=self.torch_dtype).to(self.device)
            self._parts = (processor, vision, embedder)
        return self._parts

    def embeds(self, pipe, prompt: str, reference: Image.Image, scale: float = 0.7):
        """(prompt_embeds, pooled_prompt_embeds): the encoded prompt with the reference's tokens appended."""
        import torch
        processor, vision, embedder = self._encoder()
        with torch.no_grad():
            prompt_embeds, pooled, _ = pipe.encode_prompt(prompt=prompt, prompt_2=prompt, device=self.device,
                                                          max_sequence_length=512)
            pixels = processor(images=reference_square(reference), return_tensors="pt").pixel_values.to(self.device, self.torch_dtype)
            tokens = embedder(vision(pixels).last_hidden_state).image_embeds
        tokens = tokens.to(prompt_embeds.device, prompt_embeds.dtype) * float(scale)
        return torch.cat([prompt_embeds, tokens], dim=1), pooled

    def close(self) -> None:
        if self._parts is not None:
            for module in self._parts[1:]:
                try:
                    module.to("cpu")
                except Exception:  # noqa: BLE001
                    pass
            self._parts = None
