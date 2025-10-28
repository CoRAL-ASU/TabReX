from abc import ABC, abstractmethod
from typing import Dict, List, Any

class BaseTableConverter(ABC):
    """
    Abstract base class for table to graph converters.
    
    All converters must implement the convert method.
    """
    
    @abstractmethod
    def convert(self, table_data: str) -> Dict[str, List[List[str]]]:
        """
        Convert table data to knowledge graph triplets.
        
        Args:
            table_data: Raw table data (HTML string, markdown string, etc.)
            
        Returns:
            Dictionary containing 'triplets' key with list of [head, relation, tail] triplets
        """
        pass
    
    @property
    @abstractmethod
    def converter_type(self) -> str:
        """Return the type of converter for identification."""
        pass