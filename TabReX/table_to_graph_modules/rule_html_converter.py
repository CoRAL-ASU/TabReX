from typing import Dict, List
from bs4 import BeautifulSoup
import re
from .base_converter import BaseTableConverter

class RuleHTMLConverter(BaseTableConverter):
    """
    Rule-based HTML table to knowledge graph converter.
    
    Uses BeautifulSoup to parse HTML tables and applies rule-based
    extraction to create knowledge graph triplets.
    """
    
    def __init__(self):
        super().__init__()
    
    @property
    def converter_type(self) -> str:
        return "rule_html"
    
    def convert(self, table_html: str) -> Dict[str, List[List[str]]]:
        """
        Convert HTML table to knowledge graph triplets using rule-based extraction.
        
        Args:
            table_html: HTML table string
            
        Returns:
            Dictionary with 'triplets' key containing list of [head, relation, tail]
        """
        try:
            soup = BeautifulSoup(table_html, 'html.parser')
            tables = soup.find_all('table')
            
            if not tables:
                return {"triplets": []}
            
            table = tables[0]  # Use first table found
            return self._extract_triplets_from_table(table)
            
        except Exception as e:
            print(f"Error in RuleHTMLConverter.convert: {e}")
            return {"triplets": []}
    
    def _extract_triplets_from_table(self, table) -> Dict[str, List[List[str]]]:
        """Extract triplets from a BeautifulSoup table element."""
        triplets = []
        
        # Find all rows
        rows = table.find_all('tr')
        if not rows:
            return {"triplets": []}
        
        # Try to find headers
        headers = self._extract_headers(table)
        data_rows = self._extract_data_rows(table)
        
        if not headers or not data_rows:
            # Fallback: use first row as headers
            if len(rows) > 1:
                headers = self._get_cell_texts(rows[0])
                data_rows = rows[1:]
            else:
                return {"triplets": []}
        
        # Normalize headers
        headers = [self._normalize_header(h) for h in headers]
        
        # Create triplets for each data row
        for row in data_rows:
            cells = self._get_cell_texts(row)
            if len(cells) >= 1:
                subject = cells[0]
                
                # Create triplets for each column
                for i, (header, cell_text) in enumerate(zip(headers[1:], cells[1:])):
                    if cell_text.strip():
                        relation = header
                        value = cell_text.strip()
                        triplets.append([subject, relation, value])
        
        return {"triplets": triplets}
    
    def _extract_headers(self, table) -> List[str]:
        """Extract header texts from table."""
        # Look for thead >th elements
        thead = table.find('thead')
        if thead:
            th_elements = thead.find_all('th')
            if th_elements:
                return [th.get_text(strip=True) for th in th_elements]
        
        # Look for tbody >th elements
        th_elements = table.find_all('th')
        if th_elements:
            return [th.get_text(strip=True) for th in th_elements]
        
        # Look for first row with th or strong headers
        first_row = table.find('tr')
        if first_row:
            cells = first_row.find_all(['th', 'td'])
            return [cell.get_text(strip=True) for cell in cells]
        
        return []
    
    def _extract_data_rows(self, table) -> List:
        """Extract data rows from table."""
        tbody = table.find('tbody')
        if tbody:
            return tbody.find_all('tr')
        else:
            # Skip header row if identified
            all_rows = table.find_all('tr')
            if all_rows and self._extract_headers(table):
                return all_rows[1:]  # Skip header
            return all_rows
    
    def _get_cell_texts(self, row) -> List[str]:
        """Get text content from all cells in a row."""
        cells = row.find_all(['td', 'th'])
        return [cell.get_text(strip=True) for cell in cells]
    
    def _normalize_header(self, header: str) -> str:
        """Normalize header text for use as relation."""
        # Convert to lowercase, replace spaces with underscores
        normalized = re.sub(r'[^\w\s-]', '', header.lower())
        normalized = re.sub(r'[-\s]+', '_', normalized.strip())
        return normalized
    
    def _clean_text(self, text: str) -> str:
        """Clean text content."""
        if not text:
            return ""
        
        # Remove extra whitespace and newlines
        text = ' '.join(text.split())
        return text.strip()