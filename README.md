### single-image
```bash
cargo run  # default args, use liuhaotian/llava-v1.6-vicuna-7b, default-image is image/llava_logo.png, prompt is "is this a cat?"
cargo run  -- --image-file "images/llava_v1_5_radar.jpg" --prompt "what does this picture show?"
cargo run -- --model-path "fancyfeast/llama-joycaption-beta-one-hf-llava" 
```

## task
- [x] Download the corresponding weights from Hugging Face

- [x] Load the model weights and configs
   - [x] general llava config(need to rethink what is necessary)
   - [x] Vision tower(CLIP)
      - [x] image processor(partial, the format of 'size' and 'crop size' not fully compatible with python transformer)
   - [ ] LLM
      - [x] llama/vicuna
      - [ ] mistral  

- [x] image preprocess
   - [x] clip image processor
   - [x] 'anyres' image preprocess
   - [x] 'pad' image preprocess

- [x] conv template (partial, only implement conv_llava_v1 and conv_chatml_direct, which is enough for LLaVA v1.6)

- [x] Model structure Implementation
   - [x] Vision tower
   - [x] LLM
      - [x] modify of llama code
         - [x] output embedding result
         - [x] generate from embed tensors

- [x] model forward
   - [x] Vision tower
      - [x] feature select
   - [x] LLM
   - [x] process of multiple images
      - [x] read multiple images
      - [x] multiple images patch process
   - [x] concat of image features and text features
   - [x] truncate of the concat features

- [ ] main process
   - [x] load model
   - [x] load image
   - [x] load text
   - [x] tokenize text
   - [x] forward
      - [x] single image
   - [x] output
   - [x] KV cache
   - [ ] conversation mode

- [ ] quantization
   - [ ] 4-bit
   - [ ] 8-bit


- [x] **top priority** migrate to support llava-hf series model
   - [x] determine whether it is a llava-hf model
   - [x] translate of config
   - [x] translate of model
   - [x] take care of constant such as image_token_index
   - [x] modify of image processor config

  
## Tokenizer Setup  
```bash  
conda create -n llava python=3.10  
pip install transformers protobuf
```