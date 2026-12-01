## Prototype Development for Image Generation Using the Stable Diffusion Model and Gradio Framework

**Name:** THIRUMALAI K  
**Reg No:** 212224240176  

### AIM:
To design and deploy a prototype application for image generation utilizing the Stable Diffusion model, integrated with the Gradio UI framework for interactive user engagement and evaluation.

### PROBLEM STATEMENT:
Creating custom illustrations, concept visuals, and synthetic images manually requires specialized design tools and significant time. There is a need for a text-to-image generative AI system that accepts natural-language prompts from users, synthesizes high-quality images using a pre-trained latent diffusion model (Stable Diffusion v1.5), and exposes an intuitive web interface for real-time experimentation.

### DESIGN STEPS:

#### STEP 1: Environment Setup and Device Configuration
Install the required libraries (`gradio`, `diffusers`, `transformers`, `accelerate`) and import `torch`, `gradio`, and `StableDiffusionPipeline`. Detect whether a CUDA GPU is available (`cuda` with `float16` precision, or `cpu` fallback with `float32`).

#### STEP 2: Stable Diffusion Pipeline Initialization and Inference Function
Load the pre-trained `runwayml/stable-diffusion-v1-5` diffusion pipeline onto the selected device. Define the `generate(prompt)` function to validate non-empty text prompts and run `pipe(prompt, num_inference_steps=10).images[0]` to synthesize the output image.

#### STEP 3: Gradio Web Interface Deployment
Close any previously active Gradio instances with `gr.close_all()`, construct a `gr.Interface` with a `gr.Textbox` prompt input, `gr.Image` output, and sample prompts (`examples`), and launch the application with `demo.launch(share=True)`.

### PROGRAM:

```python
import torch
import gradio as gr
from diffusers import StableDiffusionPipeline

# Step 1: Detect compute device and precision
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
print("Device:", device)

# Step 2: Load Stable Diffusion v1.5 pipeline
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5", torch_dtype=dtype
).to(device)
print("Model loaded!")


# Step 3: Define image generation function
def generate(prompt):
    if not prompt or not prompt.strip():
        return None
    return pipe(prompt, num_inference_steps=10).images[0]


# Step 4: Build and launch Gradio interface
gr.close_all()
demo = gr.Interface(
    fn=generate,
    inputs=gr.Textbox(label="Enter Your Prompt", placeholder="Describe the image...", lines=2),
    outputs=gr.Image(label="Generated Image"),
    title="Image Generation Using Stable Diffusion",
    description="Generate images from text using Stable Diffusion.",
    examples=[
        ["A golden retriever wearing sunglasses on a sunny beach"],
        ["A cozy treehouse in a glowing bioluminescent forest"],
        ["An astronaut riding a horse on Mars at sunset"]
    ]
)

demo.launch(share=True)
```

### OUTPUT:

**Model Initialization Output:**

<img width="1098" height="245" alt="Screenshot 2026-12-01 204105" src="https://github.com/user-attachments/assets/305546b5-f3fb-4bce-b0da-dfe80339ed9a" />

**Gradio Launch Output:**
<img width="1000" height="617" alt="Screenshot 2026-12-01 202747" src="https://github.com/user-attachments/assets/3934f55c-1e87-4ab4-bca1-3f2e4b9cdb0a" />
<img width="1015" height="642" alt="Screenshot 2026-12-01 201415" src="https://github.com/user-attachments/assets/548266f1-bf07-452f-805e-7a5995677310" />

<img width="1013" height="607" alt="Screenshot 2026-12-01 203539" src="https://github.com/user-attachments/assets/a6c36da1-ff1d-405d-a3e1-da51be6b0a07" />


### RESULT:
Thus, the Text-to-Image Generation prototype using the `runwayml/stable-diffusion-v1-5` Stable Diffusion model and Gradio framework (`EX07.ipynb`) was successfully implemented, executed, and verified.
