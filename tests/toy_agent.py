"""A tiny instrumented agent for SDK tests. Tests mutate PROMPT to simulate a prompt change."""
import calibragate as cg

PROMPT = "Answer briefly."
CALLS = {"tool": 0, "llm": 0}


@cg.tool
def lookup(city: str) -> dict:
    CALLS["tool"] += 1
    return {"city": city, "temp_c": len(city) * 3, "sky": "clear"}


@cg.llm(model="toy-1", provider="toy", step="answer")
def answer_model(messages: list) -> str:
    CALLS["llm"] += 1
    data = messages[-1]["content"]
    return f"Forecast: {data}"


@cg.agent("weather")
def agent(question: str) -> str:
    city = question.split()[-1].strip("?")
    try:
        data = lookup(city=city)
    except (cg.ToolTimeout, cg.ToolHTTPError):
        return "Sorry, the weather service is unavailable."
    return answer_model([{"role": "system", "content": PROMPT}, {"role": "user", "content": str(data)}])


CASES = [{"id": f"c{i}", "input": f"Weather in {c}?"} for i, c in enumerate(["Berlin", "Pune", "Oslo"])]
