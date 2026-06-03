import os
import re
from docx import Document
from docx.shared import Inches

md_path = r"C:\Users\Dell\.gemini\antigravity\brain\4b13806b-7f60-4eae-a460-921ad8906115\results\reports\Final_Academic_Report.md"
docx_path = r"C:\Users\Dell\Desktop\ipl-data-mining-project\results\reports\Final_Academic_Report.docx"

def convert_md_to_docx():
    doc = Document()
    
    with open(md_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # Check for headings
        if line.startswith('#'):
            level_match = re.match(r'^(#+)', line)
            if level_match:
                level = len(level_match.group(1))
                # docx only supports up to heading level 9
                if level > 9:
                    level = 9
                text = line[level:].strip()
                doc.add_heading(text, level=level)
                continue
        
        # Check for images
        if line.startswith('![') and '](' in line:
            alt_match = re.search(r'!\[(.*?)\]', line)
            path_match = re.search(r'\((.*?)\)', line)
            
            if path_match:
                img_path = path_match.group(1).replace('file:///', '') # Just in case
                
                # Add image if it exists
                try:
                    doc.add_picture(img_path, width=Inches(6.0))
                except Exception as e:
                    doc.add_paragraph(f"[Image missing: {img_path} - {e}]")
                
                # Add caption
                """
                if alt_match:
                    caption = doc.add_paragraph()
                    run = caption.add_run(alt_match.group(1))
                    run.italic = True
                """
                continue
                
        # Check for horizontal rules (page break)
        if line == '---':
            doc.add_page_break()
            continue
        
        # Check for captions
        if line.startswith('*Figure') and line.endswith('*'):
            caption = doc.add_paragraph()
            run = caption.add_run(line.strip('*'))
            run.italic = True
            continue
            
        # Regular paragraph
        # Strip simple bold/italic markdown characters for simplicity
        line = line.replace('**', '').replace('__', '')
        if line.startswith('* '):
            doc.add_paragraph(line[2:], style='List Bullet')
        elif re.match(r'^\d+\.\s', line):
            doc.add_paragraph(re.sub(r'^\d+\.\s', '', line), style='List Number')
        else:
            doc.add_paragraph(line)

    doc.save(docx_path)
    print(f"Successfully converted to {docx_path}")

if __name__ == "__main__":
    convert_md_to_docx()
