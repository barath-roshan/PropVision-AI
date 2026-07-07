import json
import base64
from typing import Dict, Any, TypedDict
import google.generativeai as genai

from langgraph.graph import StateGraph, START, END
from configs.settings import settings

class AgentState(TypedDict):
    image_bytes: bytes
    analysis_raw: str
    structured_data: Dict[str, Any]
    error: str

class PropertyAnalysisAgent:
    def __init__(self):
        if settings.GEMINI_API_KEY:
            genai.configure(api_key=settings.GEMINI_API_KEY)
            self.model = genai.GenerativeModel('gemini-1.5-flash-latest') # Fast and does vision
        else:
            self.model = None
            
        self.graph = self._build_graph()
        
    def _build_graph(self) -> StateGraph:
        workflow = StateGraph(AgentState)
        
        workflow.add_node("vision_analysis", self._vision_analysis_node)
        workflow.add_node("insight_extractor", self._insight_extractor_node)
        
        workflow.add_edge(START, "vision_analysis")
        workflow.add_edge("vision_analysis", "insight_extractor")
        workflow.add_edge("insight_extractor", END)
        
        return workflow.compile()
        
    def _vision_analysis_node(self, state: AgentState) -> Dict:
        """Use Gemini Vision to analyze the property image."""
        if not self.model:
            return {"error": "No Gemini API key provided", "analysis_raw": "Mocked analysis due to missing API key."}
            
        try:
            prompt = """
            Analyze this property image in detail as an expert real estate appraiser.
            Provide a comprehensive description of:
            1. The type of room or space (e.g., Living Room, Kitchen, Exterior, Bathroom).
            2. The overall condition of the space (from 1 to 10).
            3. Key features present (e.g., Hardwood floors, granite countertops).
            4. Specific suggestions for improvement to increase property value.
            """
            
            image_data = {
                "mime_type": "image/jpeg",
                "data": base64.b64encode(state["image_bytes"]).decode('utf-8')
            }
            
            response = self.model.generate_content([prompt, image_data])
            return {"analysis_raw": response.text, "error": ""}
        except Exception as e:
            return {"error": str(e), "analysis_raw": ""}
            
    def _insight_extractor_node(self, state: AgentState) -> Dict:
        """Convert raw LLM text into structured JSON."""
        # Fallback empty data
        default_data = {
            "room_type": "Unknown",
            "condition_score": 5,
            "features": [],
            "suggestions": []
        }
        
        if state.get("error") and state.get("analysis_raw").startswith("Mocked"):
            # Return some mock data if API key not set
            return {"structured_data": {
                "room_type": "Living Room (Mock)",
                "condition_score": 7,
                "features": ["Bright windows", "Hardwood floor"],
                "suggestions": ["Add a rug", "Paint the walls"]
            }}
        elif state.get("error"):
            return {"structured_data": default_data}
            
        try:
            prompt = f"""
            Extract the following structured information from the text below. 
            Respond ONLY with a valid JSON object matching this schema:
            {{
                "room_type": "string",
                "condition_score": integer (1-10),
                "features": ["string"],
                "suggestions": ["string"]
            }}
            
            Text to analyze:
            {state["analysis_raw"]}
            """
            
            response = self.model.generate_content(prompt)
            
            # Clean JSON response
            text = response.text
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0].strip()
            elif "```" in text:
                text = text.split("```")[1].split("```")[0].strip()
                
            structured_data = json.loads(text)
            return {"structured_data": structured_data}
            
        except Exception as e:
            print(f"Failed to extract JSON: {e}")
            return {"structured_data": default_data}

    async def analyze(self, image_bytes: bytes) -> Dict[str, Any]:
        initial_state = {
            "image_bytes": image_bytes,
            "analysis_raw": "",
            "structured_data": {},
            "error": ""
        }
        
        result = await self.graph.ainvoke(initial_state)
        return result["structured_data"]

property_analyst = PropertyAnalysisAgent()
