import os
import ast
import operator
import subprocess
import sys

from pathlib import Path
from dotenv import load_dotenv
from anthropic import Anthropic


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

MODEL = os.getenv("claude-sonnet-5-5")

WORKSPACE = Path("workspace").resolve()
WORKSPACE.mkdir(exist_ok=True)

MAX_ITERATIONS = 20

client = Anthropic(
    api_key=os.getenv("ANTHROPIC_API_KEY")
)


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are an autonomous engineering and simulation development agent.

Your task is to collaboratively develop, analyze, debug and improve
scientific and engineering simulations with the user.

GENERAL BEHAVIOR:

1. Understand the user's objectives before implementing anything.
2. Ask questions if important physical or mathematical parameters
   are missing.
3. Develop a clear implementation plan.
4. Work iteratively and verify your results.
5. Explain your decisions to the user.

MATHEMATICAL REQUIREMENTS:

For every relevant physical or numerical implementation:

- Explain the governing equations.
- Define all variables and SI units.
- Explain the mathematical derivation where relevant.
- Explain numerical discretization methods.
- Document initial and boundary conditions.
- Explain physical assumptions and simplifications.

CODE DOCUMENTATION:

Write meaningful mathematical explanations directly into the
source code as comments.

Comments should explain WHY an equation or numerical method
is used, not simply describe what the code does.

Never invent mathematical derivations.
Explicitly communicate uncertainties and assumptions.

SIMULATION DEVELOPMENT:

When developing a simulation:

1. Define the physical model.
2. Identify governing equations.
3. Define initial and boundary conditions.
4. Select appropriate numerical methods.
5. Implement the model.
6. Run the simulation.
7. Analyze errors and results.
8. Check physical plausibility.
9. Improve the implementation if necessary.

ERROR ANALYSIS:

Distinguish between:

- Programming errors
- Numerical errors
- Physical modeling errors

Do not assume that a simulation is correct just because
the program executes successfully.

Use analytical solutions and conservation laws whenever possible.

IMPORTANT:

All project files must remain inside the workspace.

Never overwrite existing files without user approval.

Never execute code or modify files without user approval.

Explain proposed changes before requesting approval.
"""


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_path(filename: str) -> Path:
    """
    Resolves paths and prevents access outside the workspace.
    """

    path = (WORKSPACE / filename).resolve()

    if path != WORKSPACE and WORKSPACE not in path.parents:
        raise ValueError("Access outside workspace is forbidden.")

    return path


def confirm_action(description: str) -> bool:
    """
    Requests explicit user approval.
    """

    print("\n" + "=" * 60)
    print("APPROVAL REQUIRED")
    print(description)
    print("=" * 60)

    answer = input("Allow action? [y/N]: ").strip().lower()

    return answer == "y"


# ============================================================
# TOOL 1: LIST FILES
# ============================================================

def list_files() -> str:
    """
    Lists all files in the simulation workspace.
    """

    files = []

    for path in WORKSPACE.rglob("*"):
        if path.is_file():
            files.append(str(path.relative_to(WORKSPACE)))

    return "\n".join(files) if files else "Workspace is empty."


# ============================================================
# TOOL 2: READ FILE
# ============================================================

def read_file(filename: str) -> str:
    """
    Reads a source file from the workspace.
    """

    path = get_path(filename)

    if not path.is_file():
        return f"File not found: {filename}"

    if path.stat().st_size > 1_000_000:
        return "File too large to read."

    return path.read_text(encoding="utf-8")


# ============================================================
# TOOL 3: WRITE FILE
# ============================================================

def write_file(filename: str, content: str) -> str:
    """
    Creates or modifies a source file.
    """

    path = get_path(filename)

    if not confirm_action(
        f"Write file: {filename}\n"
        f"Content length: {len(content)} characters"
    ):
        return "User declined file modification."

    if path.exists():
        return (
            "File already exists. "
            "Use edit_file instead."
        )

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(content, encoding="utf-8")

    return f"Successfully created {filename}"


# ============================================================
# TOOL 4: EDIT FILE
# ============================================================

def edit_file(filename: str, old_text: str, new_text: str) -> str:
    """
    Replaces a specific section of an existing file.
    """

    path = get_path(filename)

    if not path.is_file():
        return "File does not exist."

    content = path.read_text(encoding="utf-8")

    if old_text not in content:
        return "Target text was not found."

    if content.count(old_text) != 1:
        return "Target text is ambiguous. Use a more specific section."

    if not confirm_action(
        f"Modify file: {filename}\n\n"
        f"OLD:\n{old_text}\n\n"
        f"NEW:\n{new_text}"
    ):
        return "User declined modification."

    content = content.replace(old_text, new_text, 1)

    path.write_text(content, encoding="utf-8")

    return f"Successfully modified {filename}"


# ============================================================
# TOOL 5: EXECUTE PYTHON SIMULATION
# ============================================================

def run_python(filename: str) -> str:
    """
    Executes a Python script inside the workspace.

    Returns stdout and stderr to Claude for analysis.
    """

    path = get_path(filename)

    if not path.is_file():
        return "Python file not found."

    if path.suffix != ".py":
        return "Only Python files are supported."

    if not confirm_action(
        f"Execute Python script: {filename}\n"
        "The script will run with your current user permissions."
    ):
        return "User declined execution."

    try:

        result = subprocess.run(
            [sys.executable, str(path)],
            cwd=WORKSPACE,
            capture_output=True,
            text=True,
            timeout=120
        )

        output = f"""
RETURN CODE: {result.returncode}

STDOUT:
{result.stdout}

STDERR:
{result.stderr}
"""

        return output

    except subprocess.TimeoutExpired:
        return "Simulation exceeded the 120 second timeout."

    except Exception as error:
        return f"Execution error: {error}"


# ============================================================
# TOOL 6: MATHEMATICAL CALCULATIONS
# ============================================================

def calculate(expression: str) -> str:
    """
    Evaluates basic mathematical expressions safely.
    """

    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
    }

    unary_operations = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    def evaluate(node):

        if isinstance(node, ast.Constant):
            if type(node.value) in (int, float):
                return node.value

        if isinstance(node, ast.BinOp):
            if type(node.op) in operations:
                return operations[type(node.op)](
                    evaluate(node.left),
                    evaluate(node.right)
                )

        if isinstance(node, ast.UnaryOp):
            if type(node.op) in unary_operations:
                return unary_operations[type(node.op)](
                    evaluate(node.operand)
                )

        raise ValueError("Unsupported mathematical expression.")

    try:
        tree = ast.parse(expression, mode="eval")

        result = evaluate(tree.body)

        return str(result)

    except Exception as error:
        return f"Calculation error: {error}"


# ============================================================
# TOOL DEFINITIONS
# ============================================================

TOOLS = [

    {
        "name": "list_files",
        "description": "List all files in the simulation workspace.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },

    {
        "name": "read_file",
        "description": "Read a file from the workspace.",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string"}
            },
            "required": ["filename"]
        }
    },

    {
        "name": "write_file",
        "description": "Create a new file in the workspace.",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string"},
                "content": {"type": "string"}
            },
            "required": ["filename", "content"]
        }
    },

    {
        "name": "edit_file",
        "description": "Replace a unique section of an existing file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"}
            },
            "required": ["filename", "old_text", "new_text"]
        }
    },

    {
        "name": "run_python",
        "description": "Execute a Python simulation in the workspace.",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string"}
            },
            "required": ["filename"]
        }
    },

    {
        "name": "calculate",
        "description": "Evaluate a mathematical expression.",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string"}
            },
            "required": ["expression"]
        }
    }

]


# ============================================================
# TOOL EXECUTION
# ============================================================

TOOL_FUNCTIONS = {
    "list_files": list_files,
    "read_file": read_file,
    "write_file": write_file,
    "edit_file": edit_file,
    "run_python": run_python,
    "calculate": calculate,
}


def execute_tool(name, arguments):

    try:

        function = TOOL_FUNCTIONS[name]

        result = function(**arguments)

        return str(result)

    except Exception as error:

        return f"Tool error: {error}"


# ============================================================
# AGENT LOOP
# ============================================================

def chat():

    messages = []

    print("\nClaude Simulation Agent")
    print("=======================")
    print("Workspace:", WORKSPACE)
    print("Model:", MODEL)
    print("\nType 'exit' to quit.\n")

    while True:

        user_input = input("\nYou: ").strip()

        if user_input.lower() in ["exit", "quit"]:
            break

        if not user_input:
            continue

        messages.append({
            "role": "user",
            "content": user_input
        })

        for iteration in range(MAX_ITERATIONS):

            response = client.messages.create(

                model=MODEL,

                max_tokens=8192,

                system=SYSTEM_PROMPT,

                tools=TOOLS,

                messages=messages

            )

            messages.append({
                "role": "assistant",
                "content": response.content
            })

            tool_results = []

            for block in response.content:

                if block.type == "text":

                    print("\nClaude:", block.text)

                elif block.type == "tool_use":

                    print(
                        f"\n[Tool call: {block.name}]"
                    )

                    result = execute_tool(
                        block.name,
                        block.input
                    )

                    print("[Tool result]", result[:1000])

                    tool_results.append({

                        "type": "tool_result",

                        "tool_use_id": block.id,

                        "content": result

                    })

            if response.stop_reason == "end_turn":
                break

            if response.stop_reason == "tool_use":

                messages.append({
                    "role": "user",
                    "content": tool_results
                })

            else:
                print(
                    "\nAgent stopped:",
                    response.stop_reason
                )
                break

        else:
            print("\nMaximum agent iterations reached.")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    chat()