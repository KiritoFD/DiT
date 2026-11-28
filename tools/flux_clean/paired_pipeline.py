"""One reference per batch element; upstream image lists otherwise mean multi-reference."""
import torch
from diffusers import Flux2KleinPipeline


class PairedKleinPipeline(Flux2KleinPipeline):
    @torch.no_grad()
    def prepare_image_latents(self, images, batch_size, generator, device, dtype):
        assert len(images) == batch_size, (len(images), batch_size)
        image = torch.cat(images, dim=0).to(device=next(self.vae.parameters()).device, dtype=dtype)
        latent = self._encode_vae_image(image, generator=None)
        ids = self._prepare_image_ids([latent[:1]]).repeat(batch_size, 1, 1).to(device)
        packed = self._pack_latents(latent).to(device)
        assert packed.shape[0] == batch_size and ids.shape[:2] == packed.shape[:2]
        return packed, ids
