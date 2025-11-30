from flask import Flask, request, jsonify, render_template
from sympy import sympify, symbols, lambdify, diff
import re

app = Flask(__name__)
x = symbols('x')

def build_function(expr_str):
    try:
        # Remover "= 0" si está presente
        if '=' in expr_str:
            expr_str = expr_str.split('=')[0].strip()
        
        # Reemplazos básicos
        expr_str = expr_str.replace('^', '**')
        expr_str = expr_str.replace('cos2(x)', '(cos(x))**2')
        
        # Agregar * implícito entre número y variable
        expr_str = re.sub(r'(\d)([a-zA-Z\(])', r'\1*\2', expr_str)
        expr_str = re.sub(r'([a-zA-Z]\))(\d)', r'\1*\2', expr_str)
        
        expr = sympify(expr_str)
        f = lambdify(x, expr, 'math')
        d_expr = diff(expr, x)
        df = lambdify(x, d_expr, 'math')
        return f, df, str(expr), str(d_expr)
    except Exception as e:
        raise ValueError(f"Error en la expresión: {str(e)}")

def bisection(f, a, b, tol=1e-5, max_iter=100):
    iters = []
    fa, fb = f(a), f(b)
    
    if fa * fb > 0:
        return {"error": "f(a) y f(b) deben tener signos opuestos."}
    
    for k in range(max_iter):
        m = (a + b) / 2.0
        fm = f(m)
        err = abs(b - a) / 2.0
        
        iters.append({"k": k+1, "x": m, "fx": fm, "error": err})
        
        if abs(fm) < tol or err < tol:
            return {"root": m, "iterations": iters}
        
        if fa * fm < 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    
    return {"root": iters[-1]["x"], "iterations": iters}

def newton(f, df, x0, tol=1e-5, max_iter=100):
    iters = []
    xk = x0
    
    for k in range(max_iter):
        fx = f(xk)
        dfx = df(xk)
        
        if abs(dfx) < 1e-15:
            return {"error": "Derivada cero: cambia x0."}
        
        step = -fx / dfx
        xk1 = xk + step
        err = abs(xk1 - xk)
        
        iters.append({
            "k": k+1, 
            "x": xk, 
            "fx": fx, 
            "dfx": dfx, 
            "step": step, 
            "x_next": xk1, 
            "error": err
        })
        
        if abs(fx) < tol and err < tol:
            return {"root": xk1, "iterations": iters}
        
        xk = xk1
    
    return {"root": xk, "iterations": iters}

def secant(f, x0, x1, tol=1e-5, max_iter=100):
    iters = []
    x_prev, x_curr = x0, x1
    f_prev, f_curr = f(x_prev), f(x_curr)
    
    for k in range(max_iter):
        if abs(f_curr - f_prev) < 1e-15:
            return {"error": "f(x_n) - f(x_{n-1}) = 0: cambia semillas."}
        
        x_next = x_curr - f_curr * (x_curr - x_prev) / (f_curr - f_prev)
        f_next = f(x_next)
        err = abs(x_next - x_curr)
        
        iters.append({
            "k": k+1,
            "x_prev": x_prev,
            "x": x_curr, 
            "x_next": x_next,
            "fx_prev": f_prev,
            "fx": f_curr,
            "error": err
        })
        
        if abs(f_next) < tol and err < tol:
            return {"root": x_next, "iterations": iters}
        
        x_prev, f_prev = x_curr, f_curr
        x_curr, f_curr = x_next, f_next
    
    return {"root": x_curr, "iterations": iters}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/solve", methods=["POST"])
def solve():
    data = request.get_json()
    eq = data.get("equation", "").strip()
    method = data.get("method", "newton")
    tol = float(data.get("tol", 1e-5))
    max_iter = int(data.get("max_iter", 100))

    try:
        f, df, expr_str, d_expr_str = build_function(eq)
    except Exception as e:
        return jsonify({"error": f"Error al parsear la ecuación: {e}"}), 400

    result = {}
    try:
        if method == "bisection":
            a = float(data.get("a"))
            b = float(data.get("b"))
            result = bisection(f, a, b, tol, max_iter)
        elif method == "newton":
            x0 = float(data.get("x0"))
            result = newton(f, df, x0, tol, max_iter)
            result["derivative"] = d_expr_str
        elif method == "secant":
            x0 = float(data.get("x0"))
            x1 = float(data.get("x1"))
            result = secant(f, x0, x1, tol, max_iter)
        else:
            return jsonify({"error": "Método no reconocido."}), 400
    except Exception as e:
        return jsonify({"error": f"Error durante la iteración: {e}"}), 400

    return jsonify({"equation": expr_str, "method": method, "tol": tol, "max_iter": max_iter, **result})

if __name__ == "__main__":
    app.run(debug=True)