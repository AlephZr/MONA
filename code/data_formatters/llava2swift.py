#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Implementation helper."""

import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any


def process_conversation(conversations: List[Dict[str, str]], image_path: str) -> Dict[str, Any]:
    """Implementation helper."""
    messages = []
    
    
    if conversations and conversations[0].get("from") == "system":
        
        messages.append({"role": "system", "content": conversations[0]["value"]})
        conversations = conversations[1:]
    
    
    
    i = 0
    while i < len(conversations):
        
        if i < len(conversations) and conversations[i]["from"] == "human":
            messages.append({
                "role": "user", 
                "content": conversations[i]["value"].replace("<image>", "<image>")  
            })
        
        
        if i + 1 < len(conversations) and conversations[i + 1]["from"] in ["gpt", "assistant"]:
            messages.append({
                "role": "assistant", 
                "content": conversations[i + 1]["value"]
            })
            i += 2  
        else:
            i += 1
    
    
    swift_data = {
        "messages": messages,
    }
    
    
    if image_path:
        
        has_image_tag = any("<image>" in msg["content"] for msg in messages if msg["role"] == "user")
        if has_image_tag:
            swift_data["images"] = [image_path]
    
    return swift_data


def get_last_n_path_parts(path: str, n: int = 3) -> str:
    """Implementation helper."""
    from pathlib import Path
    
    path_obj = Path(path)
    parts = path_obj.parts
    
    if len(parts) >= n:
        
        last_parts = parts[-n:]
        return str(Path(*last_parts))
    else:
        
        return path

def convert_llava_to_swift(input_file: str, output_file: str, base_image_dir: str = None, verify_images: bool = True) -> None:
    """Implementation helper."""
    print(f"status{input_file} LLaVA data ...")
    
    
    with open(input_file, "r", encoding="utf-8") as f:
        llava_data = json.load(f)
    
    
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    
    total_items = len(llava_data)
    missing_images = 0
    recovered_images = 0
    
    
    print(f" Swift {output_file}...")
    with open(output_file, "w", encoding="utf-8") as f:
        for item in llava_data:
            
            image_path = item.get("image", "")
            if image_path and base_image_dir:
                full_image_path = os.path.join(base_image_dir, image_path)
                
                
                if verify_images and not os.path.exists(full_image_path):
                    
                    found_alternative = False
                    image_name = os.path.basename(image_path)
                    
                    
                    if base_image_dir:
                        images_dir = os.path.join(base_image_dir, "images")
                        if os.path.exists(images_dir):
                            images_path = os.path.join(images_dir, image_name)
                            if os.path.exists(images_path):
                                print(f"images directory : {image_name}")
                                full_image_path = images_path
                                found_alternative = True
                                recovered_images += 1
                        else:
                            
                            images_path = os.path.join(base_image_dir, image_name)
                            if os.path.exists(images_path):
                                print(f"base_image_dir: {image_name}")
                                full_image_path = images_path
                                found_alternative = True
                                recovered_images += 1
                            else:
                                
                                relative_path = get_last_n_path_parts(image_path, 3)
                                images_path = os.path.join(base_image_dir, relative_path)
                                if os.path.exists(images_path):
                                    print(f" using path : {relative_path}")
                                    full_image_path = images_path
                                    found_alternative = True
                                    recovered_images += 1
                    
                    
                    if not found_alternative:
                        
                        if "-" in image_name:
                            
                            prefix = image_name.split("-")[0]
                            
                            
                            dir_path = os.path.dirname(full_image_path)
                            if os.path.exists(dir_path):
                                
                                all_files = os.listdir(dir_path)
                                matching_files = [f for f in all_files if f.startswith(prefix)]
                                
                                if len(matching_files) == 1:
                                    
                                    alternative_path = os.path.join(dir_path, matching_files[0])
                                    print(f"status{matching_files[0]}status{image_name}")
                                    full_image_path = alternative_path
                                    found_alternative = True
                                    recovered_images += 1
                    
                    if not found_alternative:
                        missing_images += 1
                        print(f" warning : file does not exist : {full_image_path}")
                        if missing_images <= 5:  
                            print(f" ID: {item.get('id', ' unknown ')}")
                        elif missing_images == 6:
                            print(" warning ...")
                
                image_path = full_image_path
            
            
            swift_item = process_conversation(item.get("conversations", []), image_path)
            
            
            f.write(json.dumps(swift_item, ensure_ascii=False) + "\n")
    
    print(f" completed ! processing {len(llava_data)} data ")


def main():
    parser = argparse.ArgumentParser(description="LLaVA dataset Swift")
    parser.add_argument("--input", type=str, default="/path/to/datasets/image_text_datasets/TinyLLaVA_train/dataset/text_files/llava_v1_5_mix665k.json", help=" input LLaVAJSON file path ")
    parser.add_argument("--output", type=str, default="/path/to/datasets/image_text_datasets/TinyLLaVA_train/dataset/text_files/llava_v1_5_mix665k_swift.jsonl", help=" output SwiftJSONL file path ")
    parser.add_argument("--image_dir", type=str, default="/path/to/datasets/image_text_datasets/TinyLLaVA_train/dataset/", help=" file directory ()")
    parser.add_argument("--verify_images", type=bool, default=True, help=" whether validation file whether ")
    args = parser.parse_args()
    
    convert_llava_to_swift(args.input, args.output, args.image_dir, args.verify_images)


if __name__ == "__main__":
    main()