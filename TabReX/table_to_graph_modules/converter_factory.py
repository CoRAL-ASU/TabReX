from typing import Dict, Type
from .base_converter import BaseTableConverter

class ConverterFactory:
    """
    Factory class for creating table to graph converters.
    
    Provides a way to dynamically create and switch between different
    table conversion methods.
    """
    
    _converters: Dict[str, Type[BaseTableConverter]] = {
        'llm_html': None,
        'rule_html': None,
        'rule_md': None,
    }
    
    @classmethod
    def create_converter(cls, converter_type: str) -> BaseTableConverter:
        """
        Create a converter instance based on the specified type.
        
        Args:
            converter_type: Type of converter ('llm_html', 'rule_html', 'rule_md')
            
        Returns:
            Instance of BaseTableConverter
            
        Raises:
            ValueError: If converter_type is not supported
        """
        if converter_type not in cls._converters:
            available = ', '.join(cls._converters.keys())
            raise ValueError(
                f"Unknown converter type: {converter_type}. "
                f"Available types: {available}"
            )
        
        if converter_type == 'llm_html':
            from .llm_html_converter import LLMHTMLConverter
            return LLMHTMLConverter()
        elif converter_type == 'rule_html':
            from .rule_html_converter import RuleHTMLConverter
            return RuleHTMLConverter()
        elif converter_type == 'rule_md':
            from .rule_md_converter import RuleMarkdownConverter
            return RuleMarkdownConverter()
        else:
            raise ValueError(f"Unknown converter type: {converter_type}")
    
    @classmethod
    def get_available_types(cls) -> list[str]:
        """Return list of available converter types."""
        return list(cls._converters.keys())
    
    @classmethod
    def register_converter(cls, name: str, converter_class: Type[BaseTableConverter]):
        """
        Register a new converter type.
        
        Args:
            name: Name for the converter type
            converter_class: Class inheriting from BaseTableConverter
        """
        cls._converters[name] = converter_class