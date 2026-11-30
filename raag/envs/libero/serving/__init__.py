"""The policy servers, each in its own venv and process (openpi's websocket protocol; SAM 3 over HTTP).

    openpi_server   an openpi PyTorch checkpoint (pi0.5, pi0): RAAG's requests batched across clients, the pull, the
                    RtS-style injection
    sampling        the flow model's sampling for them: sample_n, guided_sample, inject_sample
    oft_server      OpenVLA-OFT (the official LIBERO checkpoints) behind the same protocol
    sam3_id_server  SAM 3 (+ DINOv2 crop embeddings) for RAAG's seg=sam3* perception
"""
