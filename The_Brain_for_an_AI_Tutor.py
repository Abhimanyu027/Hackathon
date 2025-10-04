import json
import operator
from typing import List, Dict, Any, Literal, TypedDict, Annotated

# --- LangChain/LangGraph Imports (assuming they are installed) ---
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI # Requires you to set OPENAI_API_KEY environment variable
from pydantic import BaseModel, Field, ValidationError
from fastapi import FastAPI
import uvicorn

# --- 1. Schemas (Tool Definitions) ---

# Common User Info Object
class UserInfo(BaseModel):
    user_id: str = Field(..., description="Unique identifier for the student")
    name: str = Field(..., description="Student's full name")
    grade_level: str = Field(..., description="Student's current grade level")
    learning_style_summary: str = Field(..., description="Summary of student's preferred learning style")
    emotional_state_summary: str = Field(..., description="Current emotional state of the student")
    mastery_level_summary: str = Field(..., description="Current mastery level description")

# Common Chat History Object
class ChatMessage(BaseModel):
    role: Literal['user', 'assistant']
    content: str

# Note Maker Input Schema (Example Tool 1)
class NoteMakerInput(BaseModel):
    user_info: UserInfo
    chat_history: List[ChatMessage]
    topic: str = Field(..., description="The main topic for note generation")
    subject: str = Field(..., description="Academic subject area")
    note_taking_style: Literal["outline", "bullet_points", "narrative", "structured"] = Field(..., description="Preferred format for the notes")
    include_examples: bool = Field(default=True, description="Whether to include examples in the notes")
    include_analogies: bool = Field(default=False, description="Whether to include analogies in the notes")

# Flashcard Generator Input Schema (Example Tool 2)
class FlashcardGeneratorInput(BaseModel):
    user_info: UserInfo
    topic: str = Field(..., description="The topic for flashcard generation")
    count: int = Field(..., description="Number of flashcards to generate", ge=1, le=20)
    difficulty: Literal["easy", "medium", "hard"] = Field(..., description="Difficulty level of the flashcards")
    subject: str = Field(..., description="Academic subject area")
    include_examples: bool = Field(default=True, description="Whether to include examples in flashcards")


# --- 2. Simulated Tool Functions (The API Wrappers) ---

def note_maker_tool(params: Dict[str, Any]) -> Dict[str, Any]:
    """Simulates a call to the Note Maker Tool API (Handles Validation and Execution)"""
    try:
        validated_input = NoteMakerInput(**params) 
    except ValidationError as e:
        return {"status": 400, "error_type": "ValidationError", "error": f"Invalid Note Maker Input: {e.errors()}"}

    # Simulate tool processing/generation based on personalized parameters
    notes_content = (
        f"Generated **{validated_input.note_taking_style}** notes on **{validated_input.topic}** "
        f"for {validated_input.user_info.name} (Style: {validated_input.user_info.learning_style_summary}). "
        f"Examples: {'Included' if validated_input.include_examples else 'Excluded'}. "
        f"Analogies: {'Included' if validated_input.include_analogies else 'Excluded'}."
    )
    
    return {
        "status": 200,
        "tool_name": "NoteMaker",
        "topic": validated_input.topic,
        "title": f"Notes on {validated_input.topic}",
        "summary": "Brief overview...",
        "note_sections": [{"content": notes_content}],
    }

def flashcard_generator_tool(params: Dict[str, Any]) -> Dict[str, Any]:
    """Simulates a call to the Flashcard Generator Tool API"""
    try:
        validated_input = FlashcardGeneratorInput(**params)
    except ValidationError as e:
        return {"status": 400, "error_type": "ValidationError", "error": f"Invalid Flashcard Input: {e.errors()}"}

    # Simulate tool processing/generation
    flashcard_summary = (
        f"Generated {validated_input.count} **{validated_input.difficulty}** flashcards on **{validated_input.topic}**. "
        f"Adapted for student's mastery level: {validated_input.user_info.mastery_level_summary}."
    )
    
    return {
        "status": 200,
        "tool_name": "FlashcardGenerator",
        "topic": validated_input.topic,
        "flashcards": [{"question": "Card 1 Q", "answer": "Card 1 A"}],
        "adaptation_details": flashcard_summary,
    }


# Map the tool names to the actual functions
TOOL_MAP = {
    "NoteMaker": note_maker_tool,
    "FlashcardGenerator": flashcard_generator_tool,
}

# Tool definitions provided to the LLM for function calling (Agent Framework - Requirement 40)
TOOL_DEFINITIONS = [
    {
        "name": "NoteMaker",
        "description": "Generates educational notes for a given topic and subject, adapting to student learning style.",
        "input_schema": NoteMakerInput.schema(),
    },
    {
        "name": "FlashcardGenerator",
        "description": "Creates a set of flashcards for vocabulary or concepts, adapted by difficulty and count.",
        "input_schema": FlashcardGeneratorInput.schema(),
    }
]

# --- 3. LangGraph Orchestrator (The Brain) ---

# Define Graph State (State Management - Requirement 58)
class OrchestratorState(TypedDict):
    student_info: UserInfo 
    user_message: str
    chat_history: Annotated[List[ChatMessage], operator.add]
    tool_call_request: Dict[str, Any] | None
    tool_response: Dict[str, Any] | None
    final_response: str | None

# Initialize LLM (Ensure OPENAI_API_KEY is set in environment)
try:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, model_kwargs={"response_format": {"type": "json_object"}})
except Exception as e:
    # Fallback/Error handling if API key is not set
    llm = None
    print("Warning: LLM not initialized. Set OPENAI_API_KEY for full functionality.")


def context_analysis_and_tool_selection(state: OrchestratorState):
    """
    (Context Analysis & Parameter Extraction - Requirement 1, 2)
    Uses LLM to analyze intent, select a tool, and infer/fill all parameters.
    """
    if not llm:
        return {"final_response": "System Error: LLM not configured to run analysis."}
        
    system_prompt = (
        "You are an expert AI orchestrator. Analyze the user's request and the student's profile "
        "(Mastery, Emotion, Learning Style) to determine the *single best* educational tool and extract "
        "*all* required parameters. **You MUST fill in missing parameters** (like 'note_taking_style', 'difficulty', 'count') "
        "by intelligently inferring values from the student's personal context and the chat history. "
        "For example, if Emotional State is 'Confused', suggest 'basic' difficulty or depth. "
        "If Learning Style is 'Visual', ensure parameters like 'include_examples' are set to True. "
        "You must output a JSON object with a single 'tool_call' key, matching one of the provided tool schemas exactly."
    )
    
    # We create a runnable that combines the LLM and the Tool Definitions
    tool_agent = llm.bind_tools(TOOL_DEFINITIONS)

    # Full prompt including the user context (Requirement 83, 685)
    full_prompt = [
        HumanMessage(content=f"STUDENT PROFILE:\n{state['student_info'].json(indent=2)}\n\n"
                            f"STUDENT REQUEST: {state['user_message']}"),
    ]
    
    # Invoke the agent to decide the tool call
    response = tool_agent.invoke(full_prompt, system=system_prompt)
    
    # LangChain's tool calling response is structured; we extract the parameters
    if response.tool_calls:
        tool_call = response.tool_calls[0]
        return {
            "tool_call_request": {
                "tool_name": tool_call.name,
                "params": tool_call.args
            }
        }
    else:
        # If no tool is called, the LLM provides a direct conversational response
        return {"final_response": response.content}


def execute_tool_call(state: OrchestratorState):
    """
    (Tool Orchestration Layer - Requirement 3)
    Calls the appropriate tool function with injected student info.
    """
    request = state["tool_call_request"]
    tool_name = request["tool_name"]
    params = request["params"]
    
    # CRITICAL: Inject user_info back into parameters to satisfy tool schema (Requirement 585)
    params['user_info'] = state['student_info'].dict()
    params['chat_history'] = state['chat_history'] # Inject chat history
    
    tool_func = TOOL_MAP.get(tool_name)
    if not tool_func:
        return {"final_response": f"Error: Tool '{tool_name}' not mapped to a function."}

    # Execute the simulated API call (handles validation internally)
    tool_result = tool_func(params)
    
    return {"tool_response": tool_result}

def format_tutor_response(state: OrchestratorState):
    """
    Handles the final output, formatting the tool result for the tutor (Requirement 36, 697).
    Also handles errors gracefully.
    """
    tool_result = state["tool_response"]
    
    if tool_result.get('status') == 400:
        # Graceful handling of validation errors (Requirement 65)
        error_details = json.dumps(tool_result.get('error', 'Unknown validation error'))
        return {"final_response": f"❌ Error (400 Bad Request): I couldn't process that request due to invalid inputs. Details: {error_details}"}
        
    if tool_result.get('status') == 200:
        # Success formatting based on tool name
        tool_name = tool_result.get('tool_name', 'tool')
        topic = tool_result.get('topic', 'the requested topic')
        
        # Personalized opening statement based on emotional state
        personalization = "Here is what I generated for you:"
        if 'Confused' in state['student_info'].emotional_state_summary:
             personalization = "Don't worry, let's simplify this. Here is the material:"
        
        # Extract content summary for a friendly response
        if tool_name == "NoteMaker":
            content_summary = tool_result['note_sections'][0]['content']
        elif tool_name == "FlashcardGenerator":
            content_summary = tool_result['adaptation_details']
        else:
            content_summary = f"Successfully received output for {tool_name} on {topic}."

        return {
            "final_response": (
                f"✅ **Tool Success ({tool_name})**! {personalization}\n\n"
                f"**Summary:** {content_summary}\n\n"
                f"*The full JSON output is available in 'tool_output'.*"
            )
        }
        
    return {"final_response": f"⚠️ An Internal Server Error (500) occurred while running the tool."}

# Build the LangGraph Workflow
def build_orchestrator_graph():
    workflow = StateGraph(OrchestratorState)

    workflow.add_node("analysis", context_analysis_and_tool_selection)
    workflow.add_node("execution", execute_tool_call)
    workflow.add_node("response_formatting", format_tutor_response)

    workflow.set_entry_point("analysis")

    # Router logic to decide if tool execution is needed
    def route_to_execution(state):
        return "execute" if state.get("tool_call_request") else "respond"

    workflow.add_conditional_edges("analysis", route_to_execution, {"execute": "execution", "respond": END})
    workflow.add_edge("execution", "response_formatting")
    workflow.add_edge("response_formatting", END)

    return workflow.compile()

# --- 4. FastAPI Service (The Entry Point) ---

# --- Mock Data for Demonstration (Requirement 686) ---
MOCK_STUDENT_INFO = UserInfo(
    user_id="student123",
    name="Alex",
    grade_level="10",
    learning_style_summary="Visual learner, prefers analogies and clear examples.",
    emotional_state_summary="Confused and needs clarification", # Set to 'Confused' to test adaptation
    mastery_level_summary="Level 4: Building foundational knowledge" # Low mastery to test adaptation
)

class OrchestratorRequest(BaseModel):
    current_message: str
    chat_history: List[Dict[str, str]]

class OrchestratorResponse(BaseModel):
    tool_used: str | None
    final_response: str
    tool_output: Dict[str, Any] | None

app = FastAPI(title="AI Tutor Orchestrator Middleware")
orchestrator_runnable = build_orchestrator_graph()

@app.post("/orchestrate", response_model=OrchestratorResponse, summary="Autonomous Tool Orchestration")
async def orchestrate_tool_call(request: OrchestratorRequest):
    """
    Receives a student message and executes the intelligent orchestration workflow.
    """
    
    # Prepare initial state
    history = [ChatMessage(role=msg['role'], content=msg['content']) for msg in request.chat_history]
    
    initial_state = {
        "student_info": MOCK_STUDENT_INFO,
        "user_message": request.current_message,
        "chat_history": history + [ChatMessage(role="user", content=request.current_message)]
    }

    # Run the autonomous workflow
    final_state = orchestrator_runnable.invoke(initial_state)

    # Format the final output
    tool_name = final_state.get("tool_call_request", {}).get("tool_name")
    
    return OrchestratorResponse(
        tool_used=tool_name,
        final_response=final_state.get("final_response"),
        tool_output=final_state.get("tool_response")
    )


# --- Example Usage (How to run the server) ---
if __name__ == "__main__":
    # Ensure you set your OPENAI_API_KEY environment variable before running.
    print("--- Starting FastAPI Orchestrator ---")
    print("API Endpoint: POST /orchestrate")
    print("Run with: uvicorn <file_name_without_py>:app --reload")
    
    # You can test this using a tool like curl or Postman:
    # Example Request Body (Try this in /docs):
    """
    {
      "current_message": "Can you give me an easy set of flashcards on Newton's Laws?",
      "chat_history": [
        {"role": "assistant", "content": "Welcome back, Alex! What do you want to learn today?"}
      ]
    }
    """
    # uvicorn your_file_name:app --reload