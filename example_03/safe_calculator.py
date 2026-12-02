"""
safe_calculator.py: calculate math expressions WITHOUT using eval().

WHY NOT eval()?
    eval("345*876") works, but eval() runs ANY Python code. If the LLM (or a
    user tricking it) sends  __import__('os').system('rm -rf ~')  as the
    "expression", eval() would run it. Never pass LLM text to eval().

HOW THIS WORKS:
    1. ast.parse() turns the text into a tree, WITHOUT running it:
           "2 + 3 * 4"  ->  Add( 2, Mult(3, 4) )
    2. We walk the tree ourselves and allow ONLY numbers and + - * / // % **
       Anything else (names, function calls, attributes ...) is rejected.
"""
import ast
import operator

# The only operations we allow, mapped to the Python function that does them.
ALLOWED_BINARY_OPERATIONS = {
    ast.Add: operator.add,        # 2 + 3
    ast.Sub: operator.sub,        # 5 - 1
    ast.Mult: operator.mul,       # 4 * 6
    ast.Div: operator.truediv,    # 7 / 2  -> 3.5
    ast.FloorDiv: operator.floordiv,  # 7 // 2 -> 3
    ast.Mod: operator.mod,        # 7 % 2  -> 1
    ast.Pow: operator.pow,        # 2 ** 10
}
ALLOWED_UNARY_OPERATIONS = {
    ast.USub: operator.neg,       # -5
    ast.UAdd: operator.pos,       # +5
}

MAX_EXPRESSION_LENGTH = 100   # refuse very long input
MAX_EXPONENT = 100            # 9**9**9 would freeze the computer
MAX_RESULT_SIZE = 10**30      # refuse absurdly large numbers


def evaluate_tree_node(node):
    """Calculate one node of the tree. Raises ValueError for anything not allowed."""
    # A plain number, e.g. 345. (type() check, because True/False also count as int)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value

    # Two numbers with an operator between them, e.g. 345 * 876
    if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_BINARY_OPERATIONS:
        left_value = evaluate_tree_node(node.left)
        right_value = evaluate_tree_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right_value) > MAX_EXPONENT:
            raise ValueError("exponent too large")
        result = ALLOWED_BINARY_OPERATIONS[type(node.op)](left_value, right_value)

    # A sign in front of a number, e.g. -5
    elif isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_UNARY_OPERATIONS:
        result = ALLOWED_UNARY_OPERATIONS[type(node.op)](evaluate_tree_node(node.operand))

    # Anything else: variable names, function calls, imports, ...
    else:
        raise ValueError("only numbers and + - * / // % ** ( ) are allowed")

    if isinstance(result, complex) or abs(result) > MAX_RESULT_SIZE:
        raise ValueError("result out of range")
    return result


def calculate_safely(expression: str) -> str:
    """Return the result as text, or 'Error: ...' if the expression is not allowed."""
    if len(expression) > MAX_EXPRESSION_LENGTH:
        return "Error: expression too long"
    try:
        expression_tree = ast.parse(expression, mode="eval")  # parse only, never run
        result = evaluate_tree_node(expression_tree.body)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as error:
        return f"Error: {error}"
    if isinstance(result, float) and result.is_integer():
        result = int(result)  # show 5 instead of 5.0
    return str(result)
