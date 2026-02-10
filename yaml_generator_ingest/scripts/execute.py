import os
import re
import json
import yaml
from jinja2 import Template
from groq import Groq
from pydantic import BaseModel, ValidationError
from typing import List

# --- CONFIGURATION ---
client = Groq(api_key="YOUR_GROQ_API_KEY")

# --- VALIDATION SCHEMA ---
# Ensures the LLM-extracted data is clean before rendering
class Column(BaseModel):
    name: str
    type: str

class EntityItem(BaseModel):
    name: str
    format: str = "csv"
    columns: List[Column]

class ExtractionSchema(BaseModel):
    bucket_name: str = "unknown"
    aws_region: str = "us-east-1"
    items: List[EntityItem]

# --- CORE LOGIC ---
def extract_placeholders(template_text):
    """Finds all {{ variable }} tags in the template."""
    return list(set(re.findall(r"\{\{\s*(\w+)\s*\}\}", template_text)))

def run_universal_accelerator(template_filename, raw_spec):
    # 1. Load the Template
    template_path = f"templates/{template_filename}"
    with open(template_path, "r") as f:
        template_content = f.read()

    # 2. Extract needed keys (To save tokens)
    keys_needed = extract_placeholders(template_content)

    # 3. LLM Call: Extract Data from Messy Spec
    # Note: We tell the LLM the structure of 'items' for repeating sections
    prompt = f"""
    Source Spec: {raw_spec}
    
    Extract values for these keys: {keys_needed}
    Requirement: 
    - For repeating sections (files/endpoints), create a list called 'items'.
    - Each item should have 'name', 'format', and a list of 'columns' (name, type).
    
    Return ONLY a JSON object.
    """

    response = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model="llama3-8b-8192", 
        response_format={"type": "json_object"}
    )
    
    raw_json = json.loads(response.choices.message.content)

    # 4. Pydantic Validation (Safe Gatekeeper)
    try:
        validated_data = ExtractionSchema(**raw_json).model_dump()
    except ValidationError as e:
        return f"Validation Error: {e.json()}"

    # 5. Jinja2 Rendering (The Python Side handles the 500 lines)
    j2_template = Template(template_content)
    final_yaml = j2_template.render(validated_data)

    # 6. Final Syntax Check
    try:
        yaml.safe_load(final_yaml)
        return final_yaml
    except yaml.YAMLError as e:
        return f"Generated YAML is invalid: {e}"

# --- TEST EXECUTION ---
if __name__ == "__main__":
    # Example S3 Spec with 5 Files
    s3_spec = """
    Bucket: prod-data-lake, Region: us-west-2. 
    Files: 
    1. sales.csv (id string, amt double)
    2. logs.json (msg string, level string)
    3. users.parquet (uid int, email string)
    4. inventory.csv (sku string, qty int)
    5. ref.csv (code string)
    """
    
    output_yaml = run_universal_accelerator("s3_source.yaml", s3_spec)
    
    # Save the output
    with open("generated_ingestion.yaml", "w") as f:
        f.write(output_yaml)
        
    print("YAML Generated Successfully!")
