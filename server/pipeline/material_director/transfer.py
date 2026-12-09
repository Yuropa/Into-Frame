"""Image-reference restyling (the Material Director's `transfer`).

Three image references were tried on textures:

  FLUX.1-Redux tokens beside the prompt (ReduxReference): OFF (Urban Riverbank's
      reference_scale: 0). Redux carries what is in the reference, not only how it looks: a
      river view painted tour boats and towers into paving, a sculpted frieze carved reliefs
      into a plain wall.
  XLabs-AI/flux-ip-adapter: changed nothing up to scale 1.0 and dissolved the texture above 2.
  SDXL with h94/IP-Adapter on the style block only (StyleReference, "InstantStyle"): ON
      (Urban Riverbank's style_transfer). The texture takes the reference's colour, grain and
      light and none of its shapes, keeps its own layout and still tiles.

A reference must show a surface to be a style reference. A photograph often has only a thin
strip of the related material (a far quay wall 20 px high): that gives its colour (tone_to),
and the photograph as a whole gives the look (pipeline/urban/materials.py, apply_style).

Models: black-forest-labs/FLUX.1-Redux-dev (cached; unused while reference_scale is 0) and,
for StyleReference, the named files of stabilityai/stable-diffusion-xl-base-1.0 (fp16) and
h94/IP-Adapter (sdxl_models/ip-adapter_sdxl.safetensors and its image encoder, 4.3 GB,
Apache-2.0), fetched by `main.py download` through the stages' model_names().
"""
from __future__ import annotations

from typing import Any, Optional

from PIL import Image

REDUX_MODEL_ID = "black-forest-labs/FLUX.1-Redux-dev"
# Style-only reference (StyleReference below): the SDXL IP-Adapter, injected into the one
# attention block that carries look and not layout ("InstantStyle"), on SDXL base. Only the
# named files of each repository are fetched (h94/IP-Adapter holds 20 GB of other variants).
STYLE_BASE_ID = "stabilityai/stable-diffusion-xl-base-1.0"
STYLE_ADAPTER_ID = "h94/IP-Adapter"
STYLE_ADAPTER_WEIGHT = "ip-adapter_sdxl.safetensors"
STYLE_MODEL_NAMES = [
    f"{STYLE_ADAPTER_ID}::sdxl_models/{STYLE_ADAPTER_WEIGHT},sdxl_models/image_encoder/config.json,"
    "sdxl_models/image_encoder/model.safetensors",
    f"{STYLE_BASE_ID}::model_index.json,scheduler/*,text_encoder/config.json,text_encoder/model.fp16.safetensors,"
    "text_encoder_2/config.json,text_encoder_2/model.fp16.safetensors,tokenizer/*,tokenizer_2/*,unet/config.json,"
    "unet/diffusion_pytorch_model.fp16.safetensors,vae/config.json,vae/diffusion_pytorch_model.fp16.safetensors",
]
MODEL_NAMES = [REDUX_MODEL_ID] + STYLE_MODEL_NAMES


def reference_square(crop: Image.Image, px: int = 384, strip: bool = False) -> Image.Image:
    """The reference as the encoder sees it: its middle square. (Mirroring a strip out to a
    square came back from the model as a kaleidoscope.) `strip`: a thin reference (a far quay
    wall is a band 40 px high) is stacked to a square instead, so the square is all that
    surface; only for a style-only reference, which takes no layout from it."""
    crop = crop.convert("RGB")
    w, h = crop.size
    if strip and max(w, h) > 2 * min(w, h):
        s = min(max(w, h), 4 * min(w, h))
        band = crop.crop(((w - s) // 2, 0, (w - s) // 2 + s, h)) if w >= h else crop.crop((0, (h - s) // 2, w, (h - s) // 2 + s))
        sq = Image.new("RGB", (s, s))
        for k in range(0, s, min(w, h)):
            sq.paste(band, (0, k) if w >= h else (k, 0))
        return sq.resize((px, px), Image.LANCZOS)
    s = min(w, h)
    crop = crop.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return crop.resize((px, px), Image.LANCZOS)


def tone_to(img: Image.Image, ref: Image.Image, max_dl: float = 100.0, chroma: float = 1.0) -> Image.Image:
    """`img` with its median colour (Lab) moved to the reference's and its spread toward the
    reference's (0.7 to 1.6 of its own). Image-to-image keeps the start's broad colour, so a
    cream wall stayed cream beside an orange cliff until the start was moved first.
    `max_dl`: the most its lightness may move. A reference is often the only stone in the
    picture and in shade (a far quay wall under trees): taken whole, its darkness came out as
    a black wall in the sun. `chroma`: the share of the colour move taken (shade is blue: the
    same strip taken whole turned cream limestone a cold blue-grey)."""
    import numpy as np
    from skimage.color import lab2rgb, rgb2lab
    a = rgb2lab(np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0)
    b = rgb2lab(np.asarray(ref.convert("RGB"), dtype=np.float64) / 255.0).reshape(-1, 3)
    flat = a.reshape(-1, 3)
    am, bm = np.median(flat, axis=0), np.median(b, axis=0)
    bm[0] = am[0] + float(np.clip(bm[0] - am[0], -max_dl, max_dl))
    bm[1:] = am[1:] + float(chroma) * (bm[1:] - am[1:])
    k = np.clip(b.std(axis=0) / np.maximum(flat.std(axis=0), 1e-3), 0.7, 1.6)
    out = np.clip(lab2rgb((a - am) * k + bm), 0.0, 1.0)
    return Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), "RGB")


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


def _wrap_convs(module) -> None:
    """Every convolution pads by wrapping, so what the model draws repeats edge to edge."""
    import torch
    for m in module.modules():
        if isinstance(m, torch.nn.Conv2d) and m.padding_mode == "zeros":
            m.padding_mode = "circular"
            m._reversed_padding_repeated_twice = tuple(x for x in reversed(m.padding) for _ in range(2))


class StyleReference:
    """A texture redrawn in the look of a reference crop, without the crop's contents: SDXL
    image-to-image with the IP-Adapter's image tokens fed to the style block only
    (up_blocks.0, second attention): the block that sets colour, grain and light. The layout
    blocks get none, so what stands in the reference (boats, windows, a frieze) is not drawn.
    The texture's own layout comes from the start image, and the convolutions wrap, so the
    result still tiles."""

    def __init__(self, device, torch_dtype: Any = None, tile: bool = True):
        self.device = device
        self.torch_dtype = torch_dtype
        self.tile = bool(tile)
        self._pipe = None

    def _pipeline(self):
        if self._pipe is None:
            import torch
            from diffusers import StableDiffusionXLImg2ImgPipeline
            # Loaded from the snapshot folders: only some files of each repository are present,
            # and by repository name diffusers asks the Hub which files there should be.
            from huggingface_hub import snapshot_download
            base, adapter = (snapshot_download(repo_id=m.partition("::")[0], allow_patterns=m.partition("::")[2].split(","),
                                               local_files_only=True) for m in reversed(STYLE_MODEL_NAMES))
            pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(base, torch_dtype=torch.float16, variant="fp16",
                                                                    use_safetensors=True)
            pipe.load_ip_adapter(adapter, subfolder="sdxl_models", weight_name=STYLE_ADAPTER_WEIGHT)
            if self.tile:
                _wrap_convs(pipe.unet)
                _wrap_convs(pipe.vae)
            pipe.set_progress_bar_config(disable=True)
            self._pipe = pipe.to(self.device)
        return self._pipe

    def restyle(self, image: Image.Image, prompt: str, reference: Image.Image, scale: float = 1.5, strength: float = 0.7,
                seed: int = 0, steps: int = 30, guidance: float = 5.0, size: int = 1024,
                tone: Optional[Image.Image] = None, max_dl: float = 100.0,
                negative: str = "objects, people, text, lettering, perspective, vignette, blurry") -> Image.Image:
        """`image` redrawn toward `reference`'s look. `scale` is the adapter's weight on the
        style block; `strength` how far the start image may be left; `tone`: a crop whose
        colour the start is first moved to (tone_to), by at most `max_dl` in lightness. Tried on an ashlar wall beside a sandstone
        cliff, a plain wall beside a carved frieze and paving beside a tree-lined quay: at 1.0
        without the tone move the wall barely changed; at 1.5 / 0.75 with it the wall took the
        reference's stone and none of its shapes; at 2.5 / 0.85 weeds and puddles appeared.
        A thin strip is no style reference (stacked to a square, a 20 px band of far quay wall
        came back as wood grain and a bridge as wallpaper): it gives its colour through `tone`,
        and the photograph as a whole is the reference then (1.0 / 0.6: a cleaner, sunlit,
        photographed surface with the layout kept and nothing of the view drawn in)."""
        import torch
        pipe = self._pipeline()
        pipe.set_ip_adapter_scale({"up": {"block_0": [0.0, float(scale), 0.0]}})
        src = tone_to(image, tone, max_dl) if tone is not None else image.convert("RGB")
        w = max(512, int(round(src.width * min(1.0, size / max(src.size)) / 64)) * 64)
        h = max(512, int(round(src.height * min(1.0, size / max(src.size)) / 64)) * 64)
        g = torch.Generator("cpu").manual_seed(int(seed))
        out = pipe(prompt=prompt, negative_prompt=negative, image=src.resize((w, h), Image.LANCZOS), strength=float(strength),
                   num_inference_steps=int(steps), guidance_scale=float(guidance), ip_adapter_image=reference_square(reference, 512),
                   generator=g).images[0]
        return out.convert("RGB").resize(src.size, Image.LANCZOS)

    def close(self) -> None:
        if self._pipe is not None:
            try:
                self._pipe.to("cpu")
            except Exception:  # noqa: BLE001
                pass
            self._pipe = None
