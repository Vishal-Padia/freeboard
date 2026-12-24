import modal

app = modal.App("freeboard-replay")
image = modal.Image.debian_slim(python_version="3.12").add_local_python_source("replay_check")


@app.function(image=image, timeout=60, retries=0)
def check_replay():
    from replay_check import main

    print("Checking two-token sampling and replay on CPU", flush=True)
    main()
    print("Two-token replay passed", flush=True)


model_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cpu")
    .uv_pip_install("transformers==4.51.3")
    .add_local_python_source("model_replay")
)


@app.function(image=model_image, cpu=2, memory=4096, timeout=300, retries=0)
def check_model_replay():
    from model_replay import run

    print("Starting fixed-weight model replay on CPU", flush=True)
    run()
