import pandas as pd
import re
from typing import Dict, List, Tuple
from .base_converter import BaseTableConverter

class RuleMarkdownConverter(BaseTableConverter):
    """
    Rule-based Markdown table to knowledge graph converter.
    
    Uses the provided markdown parsing code to convert markdown tables
    into knowledge graph triplets using pandas DataFrame.
    """
    
    def __init__(self):
        super().__init__()
    
    @property
    def converter_type(self) -> str:
        return "rule_md"
    
    def convert(self, md_table: str) -> Dict[str, List[List[str]]]:
        """
        Convert markdown table to knowledge graph triplets using rule-based extraction.
        
        Args:
            md_table: Markdown table string
            
        Returns:
            Dictionary with 'triplets' key containing list of [head, relation, tail]
        """
        try:
            # Parse markdown table to DataFrame
            df = self.parse_markdown_table(md_table)
            
            if df.empty:
                return {"triplets": []}
            
            # Convert DataFrame to triplets
            triplets = self.table_to_kg_triplets(df)
            
            return {"triplets": triplets}
            
        except Exception as e:
            print(f"Error in RuleMarkdownConverter.convert: {e}")
            return {"triplets": []}
    
    def parse_markdown_table(self, md_text: str) -> pd.DataFrame:
        """
        Parses a markdown table into a DataFrame.
        Supports multi-row headers by joining them with underscores.
        """
        lines = [line.strip() for line in md_text.strip().splitlines() if line.strip()]
        header_lines = []
        data_lines = []
        
        # Find alignment line (e.g. |----|----|) to split headers and data
        for i, line in enumerate(lines):
            if re.match(r'^\s*\|?(?:\s*:?-+:?\s*\|)+\s*', line):
                header_lines = lines[:i]
                data_lines = lines[i+1:]
                break

        # Parse header rows
        header_parts = [line.strip('|').split('|') for line in header_lines]
        header_parts = [[cell.strip() for cell in row] for row in header_parts]
        header_rows = list(map(list, zip(*header_parts)))  # Transpose

        # Join multi-row headers into flat column names
        flat_headers = ['_'.join(filter(None, parts)).strip() for parts in header_rows]

        # Parse data rows
        data_rows = [line.strip('|').split('|') for line in data_lines]
        data_rows = [[cell.strip() for cell in row] for row in data_rows]

        # Create DataFrame
        df = pd.DataFrame(data_rows, columns=flat_headers)
        #print(f"**************** Parsed DataFrame:**********************\n{df}")
        return df

    def table_to_kg_triplets(self, df: pd.DataFrame, subject_col: str = None) -> List[List[str]]:
        """
        Converts a DataFrame to knowledge graph triplets.
        Assumes each row represents one subject entity.
        """
        triplets = []

        if subject_col is None:
            subject_col = df.columns[0]  # Default to first column

        for _, row in df.iterrows():
            subject = str(row[subject_col])
            for col in df.columns:
                if col == subject_col:
                    continue
                predicate = str(col)
                obj = str(row[col])
                if pd.notnull(obj) and obj != "":
                    triplets.append([subject, predicate, obj])
        return triplets