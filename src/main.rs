mod clip;
mod clip_image_processor;
mod config;
mod constants;
mod conversation;
mod llama;
mod model;
mod utils;
use candle_transformers::generation::{LogitsProcessor, Sampling};
use config::{HFGenerationConfig, HFLLaVAConfig, HFPreProcessorConfig};
use constants::*;
use serde_json::{Value, json};
use utils::{process_image, tokenizer_image_token};

use crate::llama::Cache;
use crate::{
    config::LLaVAConfig, conversation::Conversation, model::LLaVA, utils::get_model_name_from_path,
};
use anyhow::{bail, Error as E, Result};
use candle_core::{DType, IndexOp, Tensor};
use candle_nn::VarBuilder;
use clap::Parser;
use clip_image_processor::CLIPImageProcessor;
use hf_hub::api::sync::Api; // still used for remote paths
use std::path::{Path, PathBuf};
use std::fs;
use std::io::Write;
use std::process::Command;
use tokenizers::Tokenizer;

#[derive(Parser, Debug)]
#[command(author, version, about,long_about=None)]
struct Args {
    #[arg(long, default_value = "liuhaotian/llava-v1.6-vicuna-7b")]
    model_path: String,
    #[arg(long)]
    model_base: Option<String>,
    #[arg(long, default_value = "images/llava_logo.png")]
    image_file: String, // Required
    #[arg(long)]
    conv_mode: Option<String>,
    #[arg(long, default_value_t = 0.2)]
    temperature: f32,
    #[arg(long, default_value_t = 1024)]
    max_new_tokens: usize,
    #[arg(long, action)]
    cpu: bool,
    #[arg(long, action)]
    no_kv_cache: bool,
    #[arg(long, default_value = "Is this a cat?")]
    prompt: String,
    /// The seed to use when generating random samples. Copy from candle llama. Not exist in python llava.
    #[arg(long, default_value_t = 299792458)]
    seed: u64,
}

//from https://github.com/huggingface/candle/blob/main/candle-examples/examples/clip/main.rs
fn load_image<T: AsRef<std::path::Path>>(
    path: T,
    processor: &CLIPImageProcessor,
    llava_config: &LLaVAConfig,
    dtype: DType,
) -> anyhow::Result<((u32, u32), Tensor)> {
    let img = image::ImageReader::open(path)?.decode()?;
    let img_tensor = process_image(&img, processor, llava_config)?;
    Ok(((img.width(), img.height()), img_tensor.to_dtype(dtype)?))
}

fn get_model_name(path: &str) -> String {
    // Support both remote repo ids (owner/name) and local filesystem paths.
    // For remote IDs keep the last segment after '/', for local paths use Path semantics.
    if Path::new(path).exists() {
        Path::new(path)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.to_string())
    } else {
        path.split('/').last().unwrap_or(path).to_string()
    }
}

// Helper to gather local safetensor file list similar to candle_examples::hub_load_safetensors
fn load_local_safetensors<P: AsRef<Path>>(dir: P) -> Result<Vec<String>> {
    let dir = dir.as_ref();
    // Prefer index json if present
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let v: Value = serde_json::from_slice(&fs::read(&index_path)?)?;
        if let Some(weight_map) = v.get("weight_map").and_then(|m| m.as_object()) {
            let mut files: Vec<String> = weight_map
                .values()
                .filter_map(|v| v.as_str())
                .map(|f| dir.join(f).to_string_lossy().into_owned())
                .collect();
            files.sort();
            files.dedup();
            return Ok(files);
        }
    }
    // Fallback: any *.safetensors under dir
    let mut files: Vec<String> = fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false))
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    if files.is_empty() {
        bail!("No safetensors weights found in {:?}", dir);
    }
    files.sort();
    Ok(files)
}

fn get_device_dtype() -> DType {
    let device = candle_examples::device(false).unwrap();
    device.bf16_default_to_f32()
}


fn dtype_as_str(dtype: &DType) -> &str {
    match dtype {
        DType::BF16 => "bfloat16",
        DType::F16 => "float16",
        DType::F32 => "float32",
        _ => "bfloat16"
    }
}

fn main() -> Result<()> {
    let mut args = Args::parse();
    let device = candle_examples::device(args.cpu)?;
    let model_name = get_model_name(&args.model_path);
    let is_local_dir = Path::new(&args.model_path).is_dir();

    let (mut llava_config, tokenizer, clip_vision_config, image_processor, weight_filenames) = if is_local_dir {
        println!("Loading model from local directory: {}", args.model_path);
        let root = PathBuf::from(&args.model_path);
        let config_filename = root.join("config.json");
        let generation_config_filename = root.join("generation_config.json");
        let preprocessor_config_filename = root.join("preprocessor_config.json");
        let tokenizer_filename = root.join("tokenizer.json");

        // Determine if this looks like an HF-style directory (has tokenizer.json)
        let is_hf_layout = tokenizer_filename.exists();
        if is_hf_layout {
            // Raw JSON reads
            let mut cfg_val: Value = serde_json::from_slice(&fs::read(&config_filename)?)?;
            let gen_val_opt: Option<Value> = fs::read(&generation_config_filename)
                .ok()
                .and_then(|b| serde_json::from_slice(&b).ok());
            let mut pre_val: Value = serde_json::from_slice(&fs::read(&preprocessor_config_filename)?)?;

            // Resolve BOS/EOS/PAD similar to remote branch
            let bos_from_gen = gen_val_opt.as_ref().and_then(|v| v.get("bos_token_id")).cloned();
            let eos_from_gen = gen_val_opt.as_ref().and_then(|v| v.get("eos_token_id")).cloned();
            let pad_from_gen = gen_val_opt.as_ref().and_then(|v| v.get("pad_token_id")).cloned();

            let bos = cfg_val
                .get("bos_token_id")
                .cloned()
                .or(bos_from_gen)
                .unwrap_or(json!(1));
            let eos = cfg_val
                .get("eos_token_id")
                .cloned()
                .or(eos_from_gen)
                .unwrap_or(json!(2));
            let pad = cfg_val
                .get("pad_token_id")
                .cloned()
                .or(pad_from_gen)
                .unwrap_or_else(|| eos.clone());
            let obj = cfg_val
                .as_object_mut()
                .expect("config.json must be an object");
            obj.insert("bos_token_id".to_string(), bos);
            obj.insert("eos_token_id".to_string(), eos);
            obj.insert("pad_token_id".to_string(), pad);

            fn scalarize_id(opt: Option<&Value>, default_: i64) -> (Value, i64) {
                match opt {
                    Some(Value::Number(n)) => {
                        let v = n.as_i64().unwrap_or(default_);
                        (json!(v), v)
                    }
                    Some(Value::Array(a)) => {
                        let v = a.get(0).and_then(|x| x.as_i64()).unwrap_or(default_);
                        (json!(v), v)
                    }
                    Some(other) => (other.clone(), default_),
                    None => (json!(default_), default_),
                }
            }

            // Phase 1 read
            let tc_ro = cfg_val.get("text_config");
            let bos_src = tc_ro
                .and_then(|tc| tc.get("bos_token_id"))
                .or(cfg_val.get("bos_token_id"))
                .or(gen_val_opt.as_ref().and_then(|v| v.get("bos_token_id")));
            let eos_src = tc_ro
                .and_then(|tc| tc.get("eos_token_id"))
                .or(cfg_val.get("eos_token_id"))
                .or(gen_val_opt.as_ref().and_then(|v| v.get("eos_token_id")));
            let pad_src = tc_ro
                .and_then(|tc| tc.get("pad_token_id"))
                .or(cfg_val.get("pad_token_id"))
                .or(gen_val_opt.as_ref().and_then(|v| v.get("pad_token_id")));
            let vocab_src = tc_ro
                .and_then(|tc| tc.get("vocab_size"))
                .or(cfg_val.get("vocab_size"));

            let (bos_val, _bos_num) = scalarize_id(bos_src, 128000);
            let (eos_val, eos_num) = scalarize_id(eos_src, 128001);
            let (pad_val, _pad_num) = scalarize_id(pad_src, eos_num);
            let vocab_val = vocab_src.cloned().unwrap_or(json!(128256));
            let vocab_num = vocab_val.as_u64().unwrap_or(128256) as usize;

            // Phase 2 mutate
            let root_cfg = cfg_val
                .as_object_mut()
                .expect("config.json must be an object");
            let tc_val = root_cfg
                .entry("text_config".to_string())
                .or_insert(json!({}));
            let tc = tc_val.as_object_mut().expect("text_config must be object");
            tc.insert("vocab_size".to_string(), vocab_val.clone());
            tc.insert("bos_token_id".to_string(), bos_val.clone());
            tc.insert("eos_token_id".to_string(), eos_val.clone());
            tc.insert("pad_token_id".to_string(), pad_val.clone());
            root_cfg.insert("vocab_size".to_string(), vocab_val);
            root_cfg.insert("bos_token_id".to_string(), bos_val);
            root_cfg.insert("eos_token_id".to_string(), eos_val);
            root_cfg.insert("pad_token_id".to_string(), pad_val);
            let dtype = get_device_dtype();
            let default_dtype = dtype_as_str(&dtype);
            root_cfg
                .entry("torch_dtype".to_string())
                .or_insert(json!(default_dtype));
            root_cfg
                .entry("ignore_index".to_string())
                .or_insert(json!(-100));
            root_cfg
                .entry("image_grid_pinpoints".to_string())
                .or_insert(json!([]));
            root_cfg
                .entry("use_image_newline_parameter".to_string())
                .or_insert(json!(false));

            // vision_config defaults
            let vis_cfg_ro = cfg_val.get("vision_config");
            let hidden_sz = vis_cfg_ro
                .and_then(|v| v.get("hidden_size"))
                .and_then(|v| v.as_i64())
                .unwrap_or(1024);
            let has_proj = vis_cfg_ro
                .and_then(|v| v.get("projection_dim"))
                .is_some();
            let root_obj = cfg_val
                .as_object_mut()
                .expect("config.json must be an object");
            let vc_entry = root_obj
                .entry("vision_config".to_string())
                .or_insert(json!({}));
            let vc = vc_entry.as_object_mut().expect("vision_config must be an object");
            if !has_proj {
                vc.insert("projection_dim".to_string(), json!(hidden_sz));
            }
            vc.entry("vocab_size".to_string())
                .or_insert(json!(vocab_num));

            let hf_llava_config: HFLLaVAConfig = serde_json::from_value(cfg_val)?;
            let gen_norm_val = if let Some(mut gv) = gen_val_opt {
                if let Some(obj) = gv.as_object_mut() {
                    let (bos_v, _b) = scalarize_id(obj.get("bos_token_id"), 128000);
                    let (eos_v, _e) = scalarize_id(obj.get("eos_token_id"), 128001);
                    let pad_v: Value = obj
                        .get("pad_token_id")
                        .cloned()
                        .unwrap_or_else(|| eos_v.clone());
                    obj.insert("bos_token_id".to_string(), bos_v);
                    obj.insert("eos_token_id".to_string(), eos_v.clone());
                    obj.entry("pad_token_id".to_string()).or_insert(pad_v);
                }
                gv
            } else {
                json!({
                    "bos_token_id": 128000,
                    "eos_token_id": 128001,
                    "pad_token_id": 128001
                })
            };
            let generation_config: HFGenerationConfig = serde_json::from_value(gen_norm_val)?;

            if let Some(obj) = pre_val.as_object_mut() {
                if let Some(aspect) = obj.remove("image_aspect_ratio") {
                    obj.insert("aspect_ratio_setting".to_string(), aspect);
                } else {
                    obj.insert(
                        "aspect_ratio_setting".to_string(),
                        json!("square"),
                    );
                }
                if !obj.contains_key("crop_size") {
                    obj.insert(
                        "crop_size".to_string(),
                        json!({ "height": 384, "width": 384 }),
                    );
                }
                obj.entry("do_center_crop".to_string())
                    .or_insert(json!(false));
                if let Some(size_val) = obj.get_mut("size") {
                    if let Some(size_map) = size_val.as_object_mut() {
                        if !size_map.contains_key("shortest_edge") {
                            if let Some(h) = size_map.get("height").and_then(|v| v.as_i64()) {
                                size_map.insert("shortest_edge".to_string(), json!(h));
                            } else {
                                size_map.insert("shortest_edge".to_string(), json!(384));
                            }
                        }
                    }
                } else {
                    obj.insert("size".to_string(), json!({ "shortest_edge": 384 }));
                }
            }
            let preprocessor_config: HFPreProcessorConfig = serde_json::from_value(pre_val)?;
            let llava_config = hf_llava_config.to_llava_config(
                &model_name,
                &generation_config,
                &preprocessor_config,
            );
            let tokenizer = Tokenizer::from_file(tokenizer_filename).map_err(E::msg)?;
            let clip_vision_config = hf_llava_config.to_clip_vision_config();
            let weight_filenames = load_local_safetensors(&root)?;
            (
                llava_config,
                tokenizer,
                Some(clip_vision_config),
                preprocessor_config.to_clip_image_processor(),
                weight_filenames,
            )
        } else {
            // Non-HF layout: use python tokenizer export fallback
            let config_filename = root.join("config.json");
            let llava_config: LLaVAConfig =
                serde_json::from_slice(&fs::read(config_filename)?)?;
            println!("Generating tokenizer with transformers (python) locally.");
            let cmd = format!("from transformers import AutoTokenizer;tokenizer=AutoTokenizer.from_pretrained(r'{}');tokenizer.save_pretrained('tokenizer')", args.model_path);
            let output = std::process::Command::new("python")
                .args(["-c", &cmd])
                .output()
                .expect("python error!");
            println!("python output: {:?}", output);
            let tokenizer = Tokenizer::from_file("tokenizer/tokenizer.json").map_err(E::msg)?;
            let weight_filenames = load_local_safetensors(&root)?;
            (
                llava_config.clone(),
                tokenizer,
                None,
                CLIPImageProcessor::from_pretrained(&llava_config.mm_vision_tower.unwrap())?,
                weight_filenames,
            )
        }
    } else if model_name.contains("hf") {
        // Remote HF repo, original logic
        let api = Api::new()?;
        let api = api.model(args.model_path.clone());
        println!("Fetching remote HF model files for {}", args.model_path);
        let config_filename = api.get("config.json")?;
        let generation_config_filename = api.get("generation_config.json")?;
        let preprocessor_config_filename = api.get("preprocessor_config.json")?;
        let tokenizer_filename = api.get("tokenizer.json")?;

        // Read raw JSON
        let mut cfg_val: Value = serde_json::from_slice(&std::fs::read(&config_filename)?)?;
        println!("cfg_val: {cfg_val:?}");
        let gen_val_opt: Option<Value> =
            std::fs::read(&generation_config_filename).ok().and_then(|b| serde_json::from_slice(&b).ok());
            println!("gen_val_opt: {gen_val_opt:?}");

        let mut pre_val: Value = serde_json::from_slice(&std::fs::read(&preprocessor_config_filename)?)?;

        // Resolve BOS/EOS/PAD with fallbacks:
        let bos_from_gen = gen_val_opt
            .as_ref()
            .and_then(|v| v.get("bos_token_id"))
            .cloned();
        println!("bos_from_gen");
        let eos_from_gen = gen_val_opt
            .as_ref()
            .and_then(|v| v.get("eos_token_id"))
            .cloned();
        println!("eos_from_gen");
        let pad_from_gen = gen_val_opt
            .as_ref()
            .and_then(|v| v.get("pad_token_id"))
            .cloned();
        println!("pad_from_gen");

        let bos = cfg_val.get("bos_token_id").cloned()
            .or(bos_from_gen)
            .unwrap_or(json!(1)); // LLaMA default
        println!("bos");
        let eos = cfg_val.get("eos_token_id").cloned()
            .or(eos_from_gen)
            .unwrap_or(json!(2));
        println!("eos");
        let pad = cfg_val.get("pad_token_id").cloned()
            .or(pad_from_gen)
            .unwrap_or_else(|| eos.clone()); // reuse EOS as PAD if absent
        println!("pad");

        // Inject into cfg before deserializing to HFLLaVAConfig
        let obj = cfg_val.as_object_mut().expect("config.json must be an object");
        obj.insert("bos_token_id".to_string(), bos);
        obj.insert("eos_token_id".to_string(), eos);
        obj.insert("pad_token_id".to_string(), pad);
        // helper: coerce a JSON value into a scalar ID, collapsing arrays by taking first element
        fn scalarize_id(opt: Option<&Value>, default_: i64) -> (Value, i64) {
            match opt {
                Some(Value::Number(n)) => {
                    let v = n.as_i64().unwrap_or(default_);
                    (json!(v), v)
                }
                Some(Value::Array(a)) => {
                    let v = a.get(0)
                        .and_then(|x| x.as_i64())
                        .unwrap_or(default_);
                    (json!(v), v)
                }
                Some(other) => (other.clone(), default_),
                None => (json!(default_), default_),
            }
        }


        // ---- PHASE 1: read from immutable cfg ----
        let tc_ro = cfg_val.get("text_config"); // immutable

        let bos_src = tc_ro.and_then(|tc| tc.get("bos_token_id"))
            .or(cfg_val.get("bos_token_id"))
            .or(gen_val_opt.as_ref().and_then(|v| v.get("bos_token_id")));
        let eos_src = tc_ro.and_then(|tc| tc.get("eos_token_id"))
            .or(cfg_val.get("eos_token_id"))
            .or(gen_val_opt.as_ref().and_then(|v| v.get("eos_token_id")));
        let pad_src = tc_ro.and_then(|tc| tc.get("pad_token_id"))
            .or(cfg_val.get("pad_token_id"))
            .or(gen_val_opt.as_ref().and_then(|v| v.get("pad_token_id")));
        let vocab_src = tc_ro
            .and_then(|tc| tc.get("vocab_size"))
            .or(cfg_val.get("vocab_size"));

        let (bos_val, _bos_num) = scalarize_id(bos_src, 128000); // Llama-3 BOS
        let (eos_val, eos_num) = scalarize_id(eos_src, 128001);  // Llama-3 EOS
        let (pad_val, _pad_num) = scalarize_id(pad_src, eos_num); // default PAD = EOS
        let vocab_val = vocab_src.cloned().unwrap_or(serde_json::json!(128256)); // Llama-3 default
        let vocab_num = vocab_val.as_u64().unwrap_or(128256) as usize;

        // ---- PHASE 2: write into mutable cfg (root + text_config) ----
        let root = cfg_val.as_object_mut().expect("config.json must be an object");
        let tc_val = root.entry("text_config".to_string()).or_insert(json!({}));
        let tc = tc_val.as_object_mut().expect("text_config must be an object");
        
        tc.insert("vocab_size".to_string(), vocab_val.clone());
        tc.insert("bos_token_id".to_string(), bos_val.clone());
        tc.insert("eos_token_id".to_string(), eos_val.clone());
        tc.insert("pad_token_id".to_string(), pad_val.clone());
        
        root.insert("vocab_size".to_string(), vocab_val);
        root.insert("bos_token_id".to_string(), bos_val);
        root.insert("eos_token_id".to_string(), eos_val);
        root.insert("pad_token_id".to_string(), pad_val);

        // ensure a dtype so later code doesn't panic (optional)
        root.entry("torch_dtype".to_string()).or_insert(json!("bfloat16"));
        root.entry("ignore_index".to_string())
            .or_insert(serde_json::json!(-100));  // PyTorch CrossEntropyLoss default
        root.entry("image_grid_pinpoints".to_string())
            .or_insert(serde_json::json!([]));
        root.entry("use_image_newline_parameter".to_string())
            .or_insert(serde_json::json!(false));
        // ---- ensure vision_config.projection_dim exists ----
        let vis_cfg_ro = cfg_val.get("vision_config");
        let hidden_sz = vis_cfg_ro
            .and_then(|v| v.get("hidden_size"))
            .and_then(|v| v.as_i64())
            .unwrap_or(1024); // conservative fallback if missing

        let has_proj = vis_cfg_ro
            .and_then(|v| v.get("projection_dim"))
            .is_some();

        {
            // mutate root
            let root_obj = cfg_val.as_object_mut().expect("config.json must be an object");
            let vc_entry = root_obj
                .entry("vision_config".to_string())
                .or_insert(serde_json::json!({}));
            let vc = vc_entry.as_object_mut().expect("vision_config must be an object");

            if !has_proj {
                vc.insert("projection_dim".to_string(), serde_json::json!(hidden_sz));
            }

            // <<< add this: also ensure vocab_size lives in vision_config >>>
            vc.entry("vocab_size".to_string())
                .or_insert(serde_json::json!(vocab_num));
        }

        // Now safe to parse into strongly-typed structs
        let hf_llava_config: HFLLaVAConfig = serde_json::from_value(cfg_val)?;
        // ----- normalize generation_config BEFORE deserializing -----
        let gen_norm_val = if let Some(mut gv) = gen_val_opt {
            if let Some(obj) = gv.as_object_mut() {
                // destructure the tuple to get the Value and (optionally) the numeric id
                let (bos_v, _bos_id) = scalarize_id(obj.get("bos_token_id"), 128000);
                let (eos_v, _eos_id) = scalarize_id(obj.get("eos_token_id"), 128001);

                let pad_v: Value = obj
                    .get("pad_token_id")
                    .cloned()
                    .unwrap_or_else(|| eos_v.clone()); // default pad = eos

                obj.insert("bos_token_id".to_string(), bos_v);
                obj.insert("eos_token_id".to_string(), eos_v.clone());
                obj.entry("pad_token_id".to_string()).or_insert(pad_v);
            }
            gv
        } else {
            serde_json::json!({
                "bos_token_id": 128000,
                "eos_token_id": 128001,
                "pad_token_id": 128001
            })
        };

        // Now safe to parse
        let generation_config: HFGenerationConfig = serde_json::from_value(gen_norm_val)?;

        // ensure object
        if let Some(obj) = pre_val.as_object_mut() {
            // rename image_aspect_ratio → aspect_ratio_setting
            if let Some(aspect) = obj.remove("image_aspect_ratio") {
                obj.insert("aspect_ratio_setting".to_string(), aspect);
            } else {
                obj.insert("aspect_ratio_setting".to_string(), serde_json::json!("square"));
            }

            // add crop_size if missing
            if !obj.contains_key("crop_size") {
                obj.insert(
                    "crop_size".to_string(),
                    serde_json::json!({ "height": 384, "width": 384 }),
                );
            }

            // add do_center_crop if missing
            obj.entry("do_center_crop".to_string())
                .or_insert(serde_json::json!(false));

            // normalize "size": add shortest_edge if only height/width are present
            if let Some(size_val) = obj.get_mut("size") {
                if let Some(size_map) = size_val.as_object_mut() {
                    if !size_map.contains_key("shortest_edge") {
                        if let Some(h) = size_map.get("height").and_then(|v| v.as_i64()) {
                            size_map.insert("shortest_edge".to_string(), serde_json::json!(h));
                        } else {
                            size_map.insert("shortest_edge".to_string(), serde_json::json!(384));
                        }
                    }
                }
            } else {
                obj.insert(
                    "size".to_string(),
                    serde_json::json!({ "shortest_edge": 384 }),
                );
            }
        }


        
        let preprocessor_config: HFPreProcessorConfig = serde_json::from_value(pre_val)?;
        println!("preprocessor_config");
        let llava_config = hf_llava_config.to_llava_config(&model_name, &generation_config, &preprocessor_config);

        println!("llava_config");
        let tokenizer = Tokenizer::from_file(tokenizer_filename).map_err(E::msg)?;
        println!("tokenizer");
        let clip_vision_config = hf_llava_config.to_clip_vision_config();
        println!("clip_vision_config");
        let weight_filenames = candle_examples::hub_load_safetensors(&api, "model.safetensors.index.json")?
            .into_iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        (
            llava_config,
            tokenizer,
            Some(clip_vision_config),
            preprocessor_config.to_clip_image_processor(),
            weight_filenames,
        )
    } else {
        // Remote non-HF naming fallback (still use hub for artifacts)
        let api = Api::new()?;
        let api = api.model(args.model_path.clone());
        let config_filename = api.get("config.json")?;
        let llava_config: LLaVAConfig = serde_json::from_slice(&std::fs::read(config_filename)?)?;
        println!("use python to generate tokenizer.json. Will save tokenizer to tokenizer/tokenizer.json");
        let cmd = format!("python -c \"from transformers import AutoTokenizer;tokenizer=AutoTokenizer.from_pretrained('{}');tokenizer.save_pretrained('tokenizer')\"", args.model_path);
        let output = Command::new("python")
            .args(["-c", &cmd])
            .output()
            .expect("python error!");
        println!("python output: {:?}", output);
        println!("loading tokenizer from tokenizer/tokenizer.json");
        let tokenizer = Tokenizer::from_file("tokenizer/tokenizer.json").map_err(E::msg)?;
        let weight_filenames = candle_examples::hub_load_safetensors(&api, "model.safetensors.index.json")?
            .into_iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        (
            llava_config.clone(),
            tokenizer,
            None,
            CLIPImageProcessor::from_pretrained(&llava_config.mm_vision_tower.unwrap())?,
            weight_filenames,
        )
    };

    // Determine effective dtype with CPU fallbacks (matmul on CPU may not support BF16/F16)
    let requested_dtype_str = llava_config.torch_dtype.clone();
    let mut effective_dtype = match requested_dtype_str.as_str() {
        "float16" => DType::F16,
        "bfloat16" => DType::BF16,
        _ => DType::F32,
    };
    let is_cpu = matches!(device, candle_core::Device::Cpu);
    if is_cpu {
        if matches!(effective_dtype, DType::BF16 | DType::F16) {
            println!("[dtype] CPU detected: falling back from {:?} to F32 for compatibility", effective_dtype);
            effective_dtype = DType::F32;
            llava_config.torch_dtype = "float32".to_string();
        }
    }
    let dtype = effective_dtype;
    let llama_config = llava_config.to_llama_config();

    let eos_token_id = llava_config.eos_token_id;

    println!("setting kv cache");
    let mut cache = Cache::new(!args.no_kv_cache, dtype, &llama_config, &device)?;

    println!("loading model weights");
    let mut vb = unsafe { VarBuilder::from_mmaped_safetensors(&weight_filenames, dtype, &device)? };
    // Global upcast on CPU if original requested bf16/f16 to avoid kernel unsupported ops.
    if matches!(device, candle_core::Device::Cpu) && matches!(dtype, DType::BF16 | DType::F16) {
        println!("[dtype] Upcasting all parameters to F32 for CPU execution");
        // Re-create VarBuilder with F32 target (re-mapping underlying storage lazily)
        vb = unsafe { VarBuilder::from_mmaped_safetensors(&weight_filenames, DType::F32, &device)? };
    }
    let llava: LLaVA = LLaVA::load(vb, &llava_config, clip_vision_config)?;

    println!("generating conv template");
    let image_token_se = format!(
        "{}{}{}",
        DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_END_TOKEN
    );
    let qs = if args.prompt.contains(IMAGE_PLACEHOLDER) {
        if llava_config.mm_use_im_start_end {
            args.prompt.replace(IMAGE_PLACEHOLDER, &image_token_se)
        } else {
            args.prompt.replace(IMAGE_PLACEHOLDER, DEFAULT_IMAGE_TOKEN)
        }
    } else if llava_config.mm_use_im_start_end {
        format!("{}\n{}", image_token_se, args.prompt)
    } else {
        format!("{}\n{}", DEFAULT_IMAGE_TOKEN, args.prompt)
    };

    let model_name = get_model_name_from_path(&args.model_path).to_lowercase();
    let conv_mode = if model_name.contains("llama-2") {
        "llava_llama_2"
    } else if model_name.contains("mistral") {
        "mistral_instruct"
    } else if model_name.contains("v1.6-34b") {
        "chatml_direct"
    } else if model_name.contains("v1") {
        "llava_v1"
    } else if model_name.contains("mpt") {
        "mpt"
    } else {
        "llava_v0"
    };
    if args.conv_mode.is_some() && args.conv_mode.as_deref() != Some(conv_mode) {
        println!(
            "Warning: the model is trained with {}, but you are using {}",
            conv_mode,
            args.conv_mode.as_deref().unwrap()
        );
    } else {
        args.conv_mode = Some(conv_mode.to_string());
    }

    let mut conv = match args.conv_mode {
        Some(conv_mode) => match conv_mode.as_str() {
            "chatml_direct" => Conversation::conv_chatml_direct(),
            "llava_v1" => Conversation::conv_llava_v1(),
            "llava_v0" => Conversation::conv_llava_v0(),
            other => {
                eprintln!(
                    "[warn] conversation mode '{}' not implemented, falling back to llava_v0",
                    other
                );
                Conversation::conv_llava_v0()
            }
        },
        None => bail!("conv_mode is required"),
    };
    conv.append_user_message(Some(&qs));
    conv.append_assistant_message(None);
    let prompt = conv.get_prompt();
    println!("loading image. \nDType Device support: {:?}\nSupports BF16: {}\nCPU: {}\nGPU: {}", device.bf16_default_to_f32(), device.supports_bf16(), device.is_cpu(), device.is_cuda());
    let (image_size, image_tensor) = load_image(&args.image_file, &image_processor, &llava_config, dtype)?;
    println!("Loaded Image");
    let image_tensor = image_tensor.to_device(&device)?;
    println!("Copied Image Tensor to device");
    let mut logits_processor = {
        let temperature = f64::from(args.temperature);
        let sampling = if temperature <= 0. {
            Sampling::ArgMax
        } else {
            Sampling::All { temperature }
        };
        println!("Creating LogitsProcessor from sampling");
        LogitsProcessor::from_sampling(args.seed, sampling)
    };

    // get input tokens
    println!("Creating image Tensor");
    let tokens = tokenizer_image_token(
        &prompt,
        &tokenizer,
        llava_config.image_token_index as i64,
        &llava_config,
    )?;

    let input_embeds = llava.prepare_inputs_labels_for_multimodal(&tokens, &[image_tensor], &[image_size])?;
    //inference loop, based on https://github.com/huggingface/candle/blob/main/candle-examples/examples/llama/main.rs
    let mut tokenizer = candle_examples::token_output_stream::TokenOutputStream::new(tokenizer);
    let mut index_pos = 0;
    let mut _input_embeds = input_embeds.clone();
    for index in 0..args.max_new_tokens {
        let (_, input_embeds_len, _) = _input_embeds.dims3()?;
        let (context_size, context_index) = if cache.use_kv_cache && index > 0 {
            (1, index_pos)
        } else {
            (input_embeds_len, 0)
        };
        let input = _input_embeds.i((.., input_embeds_len.saturating_sub(context_size).., ..))?;
        let logits = llava.forward(&input, context_index, &mut cache)?; //[1,32000]
        let logits = logits.squeeze(0)?;
        let (_, input_len, _) = input.dims3()?;
        index_pos += input_len;
        let next_token = logits_processor.sample(&logits)?;
        let next_token_tensor = Tensor::from_vec(vec![next_token], 1, &device)?;
        let next_embeds = llava.llama.embed(&next_token_tensor)?.unsqueeze(0)?;
        _input_embeds = Tensor::cat(&[_input_embeds, next_embeds], 1)?;
        if next_token == eos_token_id as u32 {
            break;
        }
        if let Some(t) = tokenizer.next_token(next_token)? {
            print!("{t}");
            std::io::stdout().flush()?;
        }
    }
    if let Some(rest) = tokenizer.decode_rest().map_err(E::msg)? {
        print!("{rest}");
    }

    Ok(())
}
