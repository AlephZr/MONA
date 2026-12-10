import json
import argparse
import random
import os
import base64
import csv
from tqdm import tqdm
from PIL import Image
import io
from collections import Counter
import itertools

from utils import set_random_seed

def analyze_category_mapping(l2_category_mapping):
    """Implementation helper."""
    print("\n========== analyzing l2_categorycategory relationship ==========")
    
    
    l2_category_count = len(l2_category_mapping)
    print(f"l2_category total : {l2_category_count}")
    
    
    all_categories = list(itertools.chain.from_iterable(l2_category_mapping.values()))
    unique_categories = set(all_categories)
    category_counter = Counter(all_categories)
    
    print(f"\ncategory: {len(unique_categories)}")
    print("category:")
    for category, count in sorted(category_counter.items(), key=lambda x: x[1], reverse=True):
        print(f"  {category}: {count}status")
    
    
    print("\n checking l2_categorycategory list:")
    
    
    sorted_mappings = sorted(l2_category_mapping.items(), key=lambda x: len(x[1]))
    
    
    duplicate_combinations = {}
    
    
    overlap_count = 0
    for i, (l2_cat1, cat_list1) in enumerate(sorted_mappings):
        
        cat_set1 = frozenset(cat_list1)
        
        
        if cat_set1 in duplicate_combinations:
            duplicate_combinations[cat_set1].append(l2_cat1)
            continue
            
        has_overlap = False
        for l2_cat2, cat_list2 in sorted_mappings[i+1:]:
            cat_set2 = set(cat_list2)
            
            
            intersection = cat_set1 & cat_set2
            if intersection:
                if not has_overlap:
                    print(f"\n  l2_category '{l2_cat1}' (categories: {cat_list1}):")
                    has_overlap = True
                    overlap_count += 1
                
                
                only_in_1 = cat_set1 - cat_set2
                only_in_2 = cat_set2 - cat_set1
                
                print(f"status{l2_cat2}status")
                print(f" categories: {list(intersection)}")
                if only_in_1:
                    print(f"status{l2_cat1}status{list(only_in_1)}")
                if only_in_2:
                    print(f"status{l2_cat2}status{list(only_in_2)}")
        
        
        duplicate_combinations[cat_set1] = [l2_cat1]
    
    
    print("\n identical categoryl2_category:")
    duplicate_count = 0
    for cat_set, l2_cats in duplicate_combinations.items():
        if len(l2_cats) > 1:
            duplicate_count += 1
            print(f"status{duplicate_count}: {l2_cats}")
            print(f" categories: {list(cat_set)}")
    
    print(f"\ncategory listl2_category: {overlap_count}")
    print(f" identical categoryl2_category: {duplicate_count}")
    print("========================================================\n")

def process_mmtbench_data(tsv_file, output_dir, output_file, split, max_samples=None, format_type="llava"):
    """Implementation helper."""
    
    csv.field_size_limit(2**31 - 1)  
    
    
    image_save_dir = os.path.join(output_dir, f"mmtbench_{split}_images")
    os.makedirs(image_save_dir, exist_ok=True)
    
    
    print(f" loading MMT-Bench data file : {tsv_file}")
    
    
    category_data = {}
    
    l2_category_mapping = {}
    
    print(f" processing MMT-Bench data ...")
    with open(tsv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for idx, row in enumerate(tqdm(reader)):
            
            question = row.get('question', '')
            answer = row.get('answer', '')
            index = row.get('index', str(idx))
            category = row.get('category', '')
            l2_category = row.get('l2-category', '')
            data_split = row.get('split', '')  
            
            
            image_names = []
            if 'image_path' in row and row['image_path']:
                try:
                    
                    image_paths_str = row['image_path'].strip()
                    if image_paths_str.startswith('[') and image_paths_str.endswith(']'):
                        
                        
                        paths_content = image_paths_str[1:-1].strip()
                        if paths_content:
                            
                            import re
                            
                            paths = re.findall(r'\'([^\']+)\'|\"([^\"]+)\"', paths_content)
                            image_names = [p[0] if p[0] else p[1] for p in paths]
                    else:
                        
                        image_names = [image_paths_str]
                except Exception as e:
                    print(f" warning : {idx+1} parse image_path failed : {e}")
            
            
            image_base64_list = []
            if 'image' in row and row['image']:
                image_data_str = row['image'].strip()
                if image_data_str.startswith('[') and image_data_str.endswith(']'):
                    
                    try:
                        import re
                        
                        image_data_matches = re.findall(r'\/9j\/[^\'"\],]+', image_data_str)
                        for match in image_data_matches:
                            image_base64_list.append(match)
                    except Exception as e:
                        print(f" warning : {idx+1} parse data failed : {e}")
                else:
                    
                    image_base64_list.append(image_data_str)
                    
            
            # if len(image_names) > 0 and len(image_base64_list) > 0 and len(image_names) != len(image_base64_list):
            
            
            
            
            if not image_base64_list or not answer:
                print(f" warning : {idx+1} data ,")
                continue
            
            
            options_list = []
            for option_label in ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I']:
                option_text = row.get(option_label, '')
                if option_text:  
                    options_list.append((option_label, option_text))
            
            
            if not options_list:
                print(f" warning : {idx+1}status")
                continue
            
            
            saved_image_paths = []
            
            
            for img_idx, img_base64 in enumerate(image_base64_list):
                try:
                    
                    if ',' in img_base64:
                        img_base64 = img_base64.split(',', 1)[1]
                    
                    image_data = base64.b64decode(img_base64)
                    image = Image.open(io.BytesIO(image_data))
                    
                    
                    image_filename = f"mmtbench_{split}_{index}_{img_idx}.jpg"
                    
                    image_path = os.path.join(image_save_dir, image_filename)
                    
                    
                    image.save(image_path)
                    saved_image_paths.append(image_path)
                except Exception as e:
                    print(f" warning : {idx+1}status{img_idx} failed : {e}")
            
            
            if not saved_image_paths:
                print(f" warning : {idx+1} saving ,")
                continue
            
            
            if category and l2_category:
                if l2_category not in l2_category_mapping:
                    l2_category_mapping[l2_category] = []
                if category not in l2_category_mapping[l2_category]:
                    l2_category_mapping[l2_category].append(category)
            
            
            options_text = ""
            for label, text in options_list:
                options_text += f"{label}. {text}\n"
            
            
            
            image_tags = "<image>" * len(saved_image_paths)
            question_with_images = f"{image_tags}\n{question}"
            
            
            if format_type == "llava":
                
                data_item = {
                    "id": f"mmtbench_{split}_{index}",
                    "image": saved_image_paths[0] if saved_image_paths else "",
                    "images": saved_image_paths,  
                    "category": category,
                    "l2_category": l2_category,
                    "conversations": [
                        {"from": "human", "value": f"{question_with_images}\n\n{options_text.strip()}\nAnswer the question using a single character from the given options."},
                        {"from": "gpt", "value": answer}
                    ]
                }
            else:
                
                data_item = {
                    "messages": [
                        {"role": "user", "content": f"{question_with_images}\n\n{options_text.strip()}\nAnswer the question using a single character from the given options."},
                        {"role": "assistant", "content": answer}
                    ],
                    "images": saved_image_paths,
                    "category": category,
                    "l2_category": l2_category,
                    "id": f"mmtbench_{split}_{index}"
                }
            
            
            if category not in category_data:
                category_data[category] = []
            category_data[category].append(data_item)
    
    
    mapping_file = os.path.join(output_dir, f"{split}_category_mapping.json")
    with open(mapping_file, 'w', encoding='utf-8') as f:
        json.dump(l2_category_mapping, f, ensure_ascii=False, indent=2)
    print(f" relationship saving : {mapping_file}")
    
    
    analyze_category_mapping(l2_category_mapping)
    
    
    all_data = []
    category_file_paths = {}  
    
    for category, items in category_data.items():
        
        category_items = items
        if max_samples is not None and max_samples < len(items):
            print(f"status{category} random {max_samples} data , data : {len(items)}")
            category_items = random.sample(items, max_samples)
            
        
        all_data.extend(category_items)
        
        
        category_filename = f"mmtbench_{split}_{category}_{len(category_items)}_{format_type}.{'jsonl' if format_type == 'swift' else 'json'}"
        category_file = os.path.join(output_dir, category_filename)
        
        if format_type == "swift":
            
            with open(category_file, 'w', encoding='utf-8') as f:
                for item in category_items:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
        else:
            
            with open(category_file, 'w', encoding='utf-8') as f:
                json.dump(category_items, f, ensure_ascii=False, indent=2)
                
        print(f"status{category} data saving : {category_file}status{len(category_items)} data ")
        
        
        category_file_paths[category] = os.path.abspath(category_file)
    
    
    paths_file = os.path.join(output_dir, f"{split}_category_paths_{format_type}.json")
    with open(paths_file, 'w', encoding='utf-8') as f:
        json.dump(category_file_paths, f, ensure_ascii=False, indent=2)
    print(f" file path saving : {paths_file}")
    
    return all_data

def main():
    parser = argparse.ArgumentParser(description="MMT-Bench dataset LLaVASwift")
    parser.add_argument("--tsv_file", type=str, required=True, help="MMT-Bench TSV data file path ")
    parser.add_argument("--output_dir", type=str, required=True, help=" output directory path ")
    parser.add_argument("--split", type=str, default="VAL", help=" dataset (VAL, ALL)")
    parser.add_argument("--seed", type=int, default=42, help=" random seed ")
    parser.add_argument("--max_samples", type=int, default=None, help=" sample , configure , random count sample ")
    parser.add_argument("--format", type=str, default="llava", choices=["llava", "swift"], 
                        help=" output : llava swift ( default : llava)")
    
    args = parser.parse_args()
    
    set_random_seed(args.seed)
    
    
    os.makedirs(args.output_dir, exist_ok=True)

    
    all_data = process_mmtbench_data(
        args.tsv_file,
        args.output_dir,
        None,  
        args.split,
        args.max_samples,
        args.format
    )
    
    
    # actual_samples = len(all_data)
    # output_filename = f"mmtbench_{args.split}_{actual_samples}_{args.format}.{'jsonl' if args.format == 'swift' else 'json'}"
    # output_file = os.path.join(args.output_dir, output_filename)
    
    
    
    # if args.format == "swift":
    
    #     with open(output_file, 'w', encoding='utf-8') as f:
    #         for item in all_data:
    #             f.write(json.dumps(item, ensure_ascii=False) + "\n")
    # else:
    
    #     with open(output_file, 'w', encoding='utf-8') as f:
    #         json.dump(all_data, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()