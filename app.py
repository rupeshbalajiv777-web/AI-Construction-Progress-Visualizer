import torch
import numpy as np
import gradio as gr
from PIL import Image
from diffusers import AutoPipelineForInpainting

# 1. Load Stable Diffusion Inpainting (Optimized for HP Victus RTX 2050 4GB VRAM)
MODEL_ID = "runwayml/stable-diffusion-inpainting"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

print(f"Loading AI Model on {device.upper()}... Please wait.")
pipe = AutoPipelineForInpainting.from_pretrained(
    MODEL_ID,
    torch_dtype=dtype,
    variant="fp16" if device == "cuda" else None
).to(device)

if device == "cuda":
    pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()

# 2. Module 1: CPWD Construction Productivity Norms (Sq Ft per Mason per 8-hr Day)
WALL_NORMS = {
    "4.5-inch Half-Brick Partition Wall (~90 sq ft/mason/day)": 90.0,
    "9-inch Full-Brick Main Wall (~50 sq ft/mason/day)": 50.0,
}

def slice_mask_by_percentage(mask_img, completion_pct):
    """Slices the drawn white wall mask from the bottom up based on completion %."""
    mask_np = np.array(mask_img.convert("L"))
    binary_mask = (mask_np > 128).astype(np.uint8) * 255
    
    ys, _ = np.where(binary_mask > 0)
    if len(ys) == 0:
        return Image.fromarray(binary_mask)
    
    y_min, y_max = ys.min(), ys.max()
    total_height = y_max - y_min
    built_height = int(total_height * (completion_pct / 100.0))
    cutoff_y = y_max - built_height
    
    sliced_mask = binary_mask.copy()
    sliced_mask[:cutoff_y, :] = 0
    return Image.fromarray(sliced_mask)

def simulate_construction(editor_data, masons, wall_type, target_sqft, material_style):
    if editor_data is None or editor_data.get("background") is None:
        return None, None, "Please upload a site photo and brush over the target wall area."

    bg_img = editor_data["background"].convert("RGB").resize((512, 512))
    if editor_data.get("layers") and len(editor_data["layers"]) > 0:
        alpha = editor_data["layers"][0].split()[-1].resize((512, 512))
        full_mask = alpha.point(lambda p: 255 if p > 10 else 0)
    else:
        return None, None, "Please use the brush tool to mark the area where the wall will be built."

    # Module 1: Calculate Productivity & Shortfall
    norm = WALL_NORMS[wall_type]
    expected_sqft = round(masons * norm, 1)
    missed_sqft = round(max(0.0, target_sqft - expected_sqft), 1)
    completion_pct = round(min(100.0, (expected_sqft / max(target_sqft, 1)) * 100.0), 1)

    # Module 2: Create Sliced Mask for Today's Progress
    today_mask = slice_mask_by_percentage(full_mask, completion_pct)

    # Module 3: Diffusion Inpainting for Both Visuals
    prompt = (
        f"newly built {material_style}, realistic construction site photography, "
        "natural daylight, sharp texture, clean masonry joints"
    )
    neg_prompt = "blurry, cartoon, distorted, floating bricks, painting, low quality"

    if completion_pct <= 0:
        today_img = bg_img
    elif completion_pct >= 100:
        today_img = pipe(
            prompt=prompt, negative_prompt=neg_prompt,
            image=bg_img, mask_image=full_mask, num_inference_steps=20
        ).images[0]
    else:
        today_img = pipe(
            prompt=prompt, negative_prompt=neg_prompt,
            image=bg_img, mask_image=today_mask, num_inference_steps=20
        ).images[0]

    final_img = pipe(
        prompt=prompt, negative_prompt=neg_prompt,
        image=bg_img, mask_image=full_mask, num_inference_steps=20
    ).images[0]

    report = (
        f"### Daily Construction Productivity Report\n"
        f"- **Masons Assigned:** {int(masons)} | **Standard Output:** {norm} sq ft/day\n"
        f"- **Target Wall Area:** {target_sqft} sq ft\n"
        f"- **Realistic Built Output Today:** **{expected_sqft} sq ft ({completion_pct}%)**\n"
        f"- **Missed / Shortfall Carried to Tomorrow:** **{missed_sqft} sq ft ({round(100 - completion_pct, 1)}%)**"
    )
    return today_img, final_img, report

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# AI Construction Progress & Productivity Visualizer")
    gr.Markdown("Upload a site photo, brush the planned wall area, and enter worker count to visualize daily output vs. final completion.")

    with gr.Row():
        with gr.Column(scale=1):
            image_editor = gr.ImageEditor(
                label="1. Upload Site Photo & Brush Planned Wall Area",
                type="pil",
                brush=gr.Brush(colors=["#FFFFFF"], default_size=35)
            )
            masons_input = gr.Number(label="2. Number of Masons Working Today", value=2, minimum=1, step=1)
            wall_type_input = gr.Dropdown(
                choices=list(WALL_NORMS.keys()),
                value=list(WALL_NORMS.keys())[1],
                label="3. Wall Thickness & Labor Norm"
            )
            target_input = gr.Number(label="4. Supervisor's Target Area Today (sq ft)", value=160, minimum=10)
            material_input = gr.Dropdown(
                choices=[
                    "red clay brick wall with grey cement mortar",
                    "grey concrete hollow block wall",
                    "smooth cement plastered wall"
                ],
                value="red clay brick wall with grey cement mortar",
                label="5. Wall Material Finish"
            )
            run_btn = gr.Button("Generate Productivity & Visual Forecast", variant="primary")

        with gr.Column(scale=1):
            report_output = gr.Markdown("### Productivity Report will appear here...")
            with gr.Row():
                today_output = gr.Image(label="Today's Realistic Progress")
                final_output = gr.Image(label="Final 100% Completed Wall")

    run_btn.click(
        fn=simulate_construction,
        inputs=[image_editor, masons_input, wall_type_input, target_input, material_input],
        outputs=[today_output, final_output, report_output]
    )

if __name__ == "__main__":
    demo.launch()
