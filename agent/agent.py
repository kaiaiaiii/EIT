import os
from dotenv import load_dotenv
from anthropic import Anthropic, beta_tool

load_dotenv()
message = input("Claude Message: ")


client = Anthropic(
    api_key=os.getenv("ANTHROPIC_API_KEY")
)

@beta_tool
def calculate(expression: str) -> str:
    """
    Führt eine mathematische Berechnung aus.

    Args:
        expression: Mathematischer Ausdruck.
    """
    # Nur als einfaches Demonstrationsbeispiel:
    # In produktiven Anwendungen keinen eval()-Aufruf
    # mit ungeprüfter Eingabe verwenden.
    import ast
    import operator

    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value

        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](
                evaluate(node.left),
                evaluate(node.right)
            )

        raise ValueError("Nicht erlaubter Ausdruck")

    return str(evaluate(ast.parse(expression, mode="eval").body))


tools = [calculate]

runner = client.beta.messages.tool_runner(
    model="claude-sonnet-5-5",
    max_tokens=2048,
    tools=tools,
    messages=[
        {
            "role": "user",
            "content": (
                message 
            )
        }
    ]
)

for message in runner:
    for block in message.content:
        if block.type == "text":
            print(block.text)