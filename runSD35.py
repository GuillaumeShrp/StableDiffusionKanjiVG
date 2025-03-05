import diffusers
[cls for cls in dir(diffusers) if 'SD3' in cls or 'StableDiffusion3' in cls]

import torch
from diffusers import StableDiffusion3Pipeline
from huggingface_hub import login
login(token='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')
from IPython.display import display

# Clear any leftover VRAM cache before starting
torch.cuda.empty_cache()

model_id = "stabilityai/stable-diffusion-3.5-medium"
pipe = StableDiffusion3Pipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16,  # load weights in half-precision
)

# Enable memory-efficient attention (requires xformers to be installed)
pipe.enable_xformers_memory_efficient_attention()

# Enable sliced attention computation to reduce peak memory (attention slicing)
pipe.enable_attention_slicing()

# Enable sliced VAE decoding for lower memory usage during image decoding
# pipe.enable_vae_slicing()

# Enable model CPU offloading to manage VRAM usage (moves modules to CPU when not in use)
pipe.enable_model_cpu_offload()

# Define the prompt and output image dimensions
prompt = "A beautiful sunset over the city"
token_count = len(pipe.tokenizer.encode(prompt))
print(f"Token count in prompt: {token_count}")

width, height = 800, 560   # output image size

# Clear VRAM cache after inference to free up GPU memory
torch.cuda.empty_cache()

# Run the text-to-image generation
result = pipe(
    prompt=prompt,
    height=height,
    width=width,
    num_inference_steps=60,    # number of diffusion steps (adjustable)
    guidance_scale=5         # CFG scale for prompt adherence (adjustable)
)

image = result.images[0]
image.save("output.png")