import json
import os
from openai import OpenAI
from pydantic import BaseModel, Field
from typing import List, Optional
from .base_converter import BaseTableConverter

class KnowledgeGraph(BaseModel):
    triplets: List[List[str]] = Field(...)

class LLMHTMLConverter(BaseTableConverter):
    """
    LLM-based HTML table to knowledge graph converter.
    
    Uses OpenAI GPT-4o to convert HTML table strings into
    knowledge graph triplets following standardized grammar.
    """
    
    def __init__(self):
        super().__init__()
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("🚨 OPENAI_API_KEY environment variable is not set!")
        
        self.client = OpenAI(api_key=api_key)
        self.model = "gpt-4o"
    
    @property
    def converter_type(self) -> str:
        return "llm_html"
    
    def convert(self, table_html: str) -> dict:
        """
        Convert HTML table to knowledge graph triplets using LLM.
        
        Args:
            table_html: HTML table string
            
        Returns:
            Dictionary with 'triplets' key containing list of [head, relation, tail]
        """
        system_prompt = """
You are a highly precise data structuring agent. Your mission is to convert information from any source (table or text) into a standardized knowledge graph of `[subject, property, value]` triplets.

**--- THE GOLDEN RULE: STANDARDIZED GRAMMAR ---**

You MUST follow this strict grammar for creating triplets. This is the most important rule.

**1. The `head` is the PRIMARY SUBJECT:**
   - This should be the main entity the fact is about, like "aboriginal population", "non-aboriginal population", or "difference_aboriginal_vs_non_aboriginal".

**2. The `relation` is a NORMALIZED PROPERTY KEY:**
   - Create the relation by combining the core concept and its conditions in a consistent `concept_condition` format.
   - Use underscores `_` as separators.
   - All text should be lowercase.
   - **Example Construction:**
     - Core Concept: "participation rate"
     - Condition: "married or common-law"
     - **Resulting Relation:** `participation_rate_married_or_common_law`
   - **Another Example:**
     - Core Concept: "employment rate difference"
     - Condition: "single or previously married"
     - **Resulting Relation:** `employment_rate_difference_single_or_previously_married`

**3. The `tail` is the CLEAN VALUE:**
   - This should be the most atomic data point, like "81.9%", "7.0 percentage points", etc.
   - **IMPORTANT:** If the table includes units (such as %, millions, dollars, etc.), you MUST explicitly include the unit in the tail value (e.g., "81.9%", "448.6 million", "100 USD"). Do NOT omit or normalize away units.
**--- EXAMPLE OF APPLYING THE GRAMMAR ---**

- **Source Information:** "For the non-aboriginal population, the unemployment rate for those who are single or previously married was 8.2%."
- **Step 1 (Identify Subject):** "non-aboriginal population" -> This is the `head`.
- **Step 2 (Identify Property):** The property is "unemployment rate" for "single or previously married".
  - Normalize it: `unemployment_rate_single_or_previously_married` -> This is the `relation`.
- **Step 3 (Identify Value):** "8.2%" -> This is the `tail`.
- **Final Correct Triple:** `["non-aboriginal population", "unemployment_rate_single_or_previously_married", "8.2%"]`

Apply this standardized grammar to ALL inputs to ensure the resulting graphs are perfectly aligned.
"""

        user_prompt = f"""
Follow the standardized grammar defined in the system prompt to convert the input into triplets.

**Task Input:**
Input HTML:
{table_html}
"""

        try:
            response = self.client.responses.parse(
                model=self.model,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                text_format=KnowledgeGraph,
                temperature=0.0,
                top_p=0.2
            )
            return response.output_parsed.model_dump()
        except Exception as e:
            print("Error in LLMHTMLConverter.convert")
            print(f"An error occurred while calling OpenAI API: {e}")
            return {"triplets": []}