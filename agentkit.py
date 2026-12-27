"""agentkit.py: the course toolkit for QM 69500 Agentic AI for Business Analytics.

It holds the small pieces that every notebook uses, so the notebooks stay short:
  connect(...)          choose a free model, or replay saved runs without a key
  ask(...)              one question, one answer, no tools
  ask_model(...)        send a full conversation to the model
  Tool(...)             a job the agent can do: a name, a description, and a function
  run_agent(...)        the agent loop: think, act, look, repeat, stop
  show_trace(...)       print what an agent did, step by step
  load_caseys(), run_sql(...), load_iowa(...), load_documents(...)   the course data
  check_answer(...)     compare an answer with the right number or the right words
  run_tests(...), scorecard(...)   test an agent with known answers (NB06)
  open_challenge(...)   open the Challenge of a class with its class code
  python_tool(...)      a tool that runs Python code on your tables (NB03)
  Library(...)          documents cut into passages, with a search (NB04)
  connect_mcp(...)      plug in the tools of an MCP server (NB07)

You read this same loop, line by line, in notebook NB02. Nothing here is hidden magic.
"""
import base64, csv, dataclasses, gzip, hashlib, hmac, io, json, os, re, sqlite3, time, types, urllib.request, zlib
from typing import Callable

KIT_URL = "https://raw.githubusercontent.com/davi-moreira/qm695-course-kit/main/"
RANDOM_SEED = 695

SERVICES = {
    "Purdue GenAI Studio": {"url": "https://genai.rcac.purdue.edu/api", "secret": "PURDUE_GENAI_KEY",
                            "model": "gpt-oss:120b", "backup": "gemma4:26b-a4b", "per_minute": 18},
    "Google Gemini": {"url": "https://generativelanguage.googleapis.com/v1beta/openai/", "secret": "GEMINI_API_KEY",
                      "model": "gemini-3.5-flash-lite", "per_minute": 14},
    "Saved runs (no key)": {"url": None, "secret": None, "model": "saved runs", "per_minute": 10_000},
}
STATE = {"client": None, "model": None, "choice": None, "per_minute": 18, "calls": [], "waited": 0.0,
         "backup": None, "saved": None, "seen": {}, "record": None}


# ----------------------------------------------------------------- files that come with the course
def fetch(path):
    """Download one course file once, and return where it was saved."""
    local = os.path.join("course_files", path)
    if not os.path.exists(local):
        os.makedirs(os.path.dirname(local), exist_ok=True)
        urllib.request.urlretrieve(KIT_URL + path, local + ".part")
        os.replace(local + ".part", local)                  # a file cut in the middle is never kept
    return local


# ----------------------------------------------------------------- the model
def connect(choice="Purdue GenAI Studio"):
    """Open the connection to one service. Your key stays in Colab Secrets; it is never printed."""
    if choice not in SERVICES:
        raise ValueError("Choose one of: " + ", ".join(SERVICES))
    service = SERVICES[choice]
    STATE.update(choice=None, model=None, backup=service.get("backup"), per_minute=service["per_minute"], client=None)
    if service["url"] is None:
        load_saved_runs()
        STATE.update(choice=choice, model=service["model"])
        print("Connected to the saved runs. They replay the course examples only. "
              "To try your own text, choose a live model.")
        return
    import openai
    test_url = os.environ.get("AGENTKIT_TEST_URL")          # used only to test the notebooks
    if test_url:
        key, url = "test", test_url
        STATE["per_minute"] = 10_000
    else:
        url = service["url"]
        from google.colab import userdata
        try:
            key = userdata.get(service["secret"])
        except Exception as problem:
            raise RuntimeError(f"Colab did not find the key {service['secret']}. Click the key icon on the left, add it with "
                               "exactly this name, and turn on Notebook access. NB00 shows how.") from problem
    STATE.update(choice=choice, model=service["model"],
                 client=openai.OpenAI(base_url=url, api_key=key.strip(), timeout=45 if STATE["backup"] else 75, max_retries=0))
    print("Connected to", STATE["model"])


def _reason(error):
    """The words of the service about a problem. Some versions of the library keep them out of the error text."""
    reply = getattr(error, "response", None)
    try:
        return f"{error} {reply.text if reply is not None else ''}"[:2000]
    except Exception:
        return str(error)


def _use_backup():
    """The main model of this service does not answer: move to its second model, once, and say so."""
    if not STATE["backup"]:
        return False
    print(f"        ({STATE['model']} is not answering now. From here on, this notebook uses {STATE['backup']}, "
          "another free model of the same service. Answers can differ a little.)")
    STATE.update(model=STATE["backup"], backup=None, client=STATE["client"].with_options(timeout=75))
    return True


def _keep_pace():
    """Free services limit the calls per minute. Wait here when we are close to the limit."""
    now = time.time()
    STATE["calls"] = [t for t in STATE["calls"] if now - t < 60]
    if len(STATE["calls"]) >= STATE["per_minute"]:
        wait = 61 - (now - STATE["calls"][-STATE["per_minute"]])
        if wait > 5:
            print(f"        (waiting {wait:.0f} seconds: the free service limits the calls per minute)")
        time.sleep(max(0, wait))
        STATE["waited"] += max(0, wait)
    STATE["calls"].append(time.time())


def _request_id(messages, tools):
    """A short code for one request. The same conversation always has the same code."""
    clean = []
    for m in messages:
        calls = [[c["function"]["name"], c["function"]["arguments"]] for c in (m.get("tool_calls") or [])]
        clean.append([m["role"], m.get("content") or "", calls])
    text = json.dumps([clean, [t["function"] for t in tools or []]], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def load_saved_runs():
    if STATE["saved"] is None:
        STATE["saved"] = json.load(open(fetch("saved_runs/saved_runs.json"), encoding="utf-8"))
    return STATE["saved"]


def _to_object(value):
    if isinstance(value, dict):
        return types.SimpleNamespace(**{k: _to_object(v) for k, v in value.items()})
    return [_to_object(v) for v in value] if isinstance(value, list) else value


def ask_model(messages, tools=None):
    """Send the conversation to the model. Return its message and the tokens it read and wrote."""
    if STATE["choice"] is None:
        raise RuntimeError("No model yet. Run the cell with connect(...) first.")
    code = _request_id(messages, tools)
    if STATE["client"] is None:                                              # saved runs
        options = load_saved_runs().get(code)
        if not options:
            raise RuntimeError("There is no saved run for this text. Saved runs cover the course examples only. "
                               "Choose a live model in the setup section and run again.")
        turn = STATE["seen"].get(code, 0)
        STATE["seen"][code] = turn + 1
        return options[turn % len(options)]

    import openai
    problem, slow = "empty reply", 0
    for wait in [0, 5, 15, 45]:
        if wait > 5:
            print(f"        (the free service is busy; trying again in {wait} seconds)")
        time.sleep(wait)
        STATE["waited"] += wait
        _keep_pace()
        try:
            extra = {"tools": tools} if tools else {}
            reply = STATE["client"].chat.completions.create(model=STATE["model"], messages=messages, stream=False, **extra)
            if reply and getattr(reply, "choices", None):
                message = reply.choices[0].message.model_dump(exclude_none=True)
                usage = reply.usage
                result = {"message": message, "read": (usage.prompt_tokens or 0) if usage else 0,
                          "written": (usage.completion_tokens or 0) if usage else 0}
                if STATE["record"] is not None:
                    STATE["record"].setdefault(code, []).append(result)
                return result
        except openai.APITimeoutError:                                       # no answer at all: do not make the class wait
            if _use_backup():
                continue
            problem, slow = "no answer from the model", slow + 1
            if slow == 2:
                break
            print("        (no answer from the free service yet; trying one more time)")
        except (openai.RateLimitError, openai.InternalServerError, openai.APIConnectionError) as error:
            problem = _reason(error)[:300]
            if "per day" in _reason(error).lower() or "perday" in _reason(error).lower():      # waiting does not help here
                raise RuntimeError(f"You have used all free calls of {STATE['choice']} for today. Choose the other model in the "
                                   "setup cell and run it again, or continue tomorrow. Your work in this notebook is not lost.") from None
        except (openai.BadRequestError, openai.NotFoundError) as error:      # GenAI Studio reports its rate limit as error 400
            if "model not found" in _reason(error).lower() and _use_backup():
                continue
            if "rate limit" not in _reason(error).lower():
                raise
            problem = _reason(error)[:300]
    raise RuntimeError("The free service is busy. Wait one minute and run the cell again, or choose the other model in the setup cell. "
                       "Last message: " + problem)


def ask(question, rule=None):
    """One question, one answer, no tools. This is a chatbot."""
    messages = ([{"role": "system", "content": rule}] if rule else []) + [{"role": "user", "content": question}]
    return ask_model(messages)["message"].get("content") or ""


# ----------------------------------------------------------------- tools and the agent loop
@dataclasses.dataclass
class Tool:
    """A job the agent can do.

    name         a short name without spaces, such as "run_sql"
    description  the job instruction the model reads before it decides to use the tool
    inputs       what the model must send, such as {"query": "One SQLite SELECT query"}
    function     the Python function that does the work and returns text
    """
    name: str
    description: str
    inputs: dict
    function: Callable

    def card(self):
        """The tool as the model sees it."""
        fields = {k: {"type": "string", "description": v} for k, v in self.inputs.items()}
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                "parameters": {"type": "object", "properties": fields, "required": list(fields)}}}


def run_agent(question, rule, tools, max_steps=8, show=True):
    """The agent loop: think, act, look, repeat, stop. Returns the answer, the trace, and what the run used."""
    box = {t.name: t for t in tools}
    cards = [t.card() for t in tools] or None
    messages = [{"role": "system", "content": rule}, {"role": "user", "content": question}]
    run = {"question": question, "answer": "Stopped: step limit reached.", "calls": 0, "read": 0, "written": 0, "trace": []}
    start, waited = time.time(), STATE["waited"]
    for step in range(1, max_steps + 1):
        reply = ask_model(messages, cards)                                   # THINK
        message = reply["message"]
        messages.append(message)
        run["calls"] += 1
        run["read"] += reply["read"]
        run["written"] += reply["written"]
        if not message.get("tool_calls"):                                    # STOP
            run["answer"] = message.get("content") or ""
            break
        for call in message["tool_calls"]:                                   # ACT
            name, sent = call["function"]["name"].split("<|")[0].strip(), call["function"]["arguments"]
            try:
                inputs = json.loads(sent or "{}")
                known = {k: v for k, v in inputs.items() if name in box and k in box[name].inputs}   # extra inputs are ignored
                result = box[name].function(**known) if name in box else f"ERROR: there is no tool called {name}."
            except Exception as error:
                inputs, result = sent, f"ERROR: {error}"
            result = result if isinstance(result, str) else json.dumps(result, default=str)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})   # LOOK
            run["trace"].append({"step": step, "tool": name, "sent": inputs, "result": result})
            if show:
                _print_step(run["trace"][-1])
    run["seconds"] = round(max(0, time.time() - start - (STATE["waited"] - waited)), 1)
    if show:
        print("ANSWER ", run["answer"])
        print(f"        ({run['calls']} model call{'s' if run['calls'] != 1 else ''}, {run['seconds']} seconds)\n")
    return run


def _print_step(s, width=300):
    sent = s["sent"]
    if isinstance(sent, dict):
        sent = " | ".join(str(v) for v in sent.values())
    sent = str(sent)
    if "\n" in sent.strip():
        sent = "\n" + "\n".join("          " + line for line in sent.strip().splitlines())
    print(f"Step {s['step']}  ACT   {s['tool']}: {sent}")
    look = " ".join(s["result"].split())
    print("        LOOK ", look[:width] + (" ..." if len(look) > width else ""))


def show_trace(run, width=300):
    """Print one finished run again: the question, each step, and the answer."""
    print("QUESTION", run["question"])
    for s in run["trace"]:
        _print_step(s, width)
    print("ANSWER ", run["answer"])


# ----------------------------------------------------------------- the course data
def load_caseys(path="caseys.db"):
    """Build a small database with the results that Casey's reported to the SEC. Two tables: results and fuel."""
    if os.path.exists(path):                                                 # always start from an empty file, so every run is the same
        os.remove(path)
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE results (fiscal_year INTEGER, fiscal_quarter TEXT, category TEXT, revenue REAL, cost REAL)")
    db.execute("CREATE TABLE fuel (fiscal_year INTEGER, fiscal_quarter TEXT, gallons REAL)")
    rows = list(csv.DictReader(open(fetch("data/caseys/caseys_by_category.csv"), encoding="utf-8")))
    db.executemany("INSERT INTO results VALUES (?,?,?,?,?)",
                   [(int(r["fiscal_year"]), r["fiscal_quarter"], r["category"], float(r["revenue_thousands"]),
                     float(r["cost_thousands"])) for r in rows])
    fuel = list(csv.DictReader(open(fetch("data/caseys/caseys_by_quarter.csv"), encoding="utf-8")))
    db.executemany("INSERT INTO fuel VALUES (?,?,?)",
                   [(int(r["fiscal_year"]), r["fiscal_quarter"], float(r["fuel_gallons_thousands"])) for r in fuel])
    db.commit()
    db.close()
    print(f"Database ready: {len(rows)} rows in results, {len(fuel)} rows in fuel.")


def run_sql(query, path="caseys.db"):
    """Run one query on a read-only copy. Return the rows, or the error, so the agent can correct itself."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        result = db.execute(query)
        columns = [c[0] for c in result.description]
        return json.dumps({"columns": columns, "rows": result.fetchmany(50)})
    except Exception as error:
        return json.dumps({"error": str(error)})
    finally:
        db.close()


def caseys_table(name="caseys_by_quarter"):
    """One of the Casey's tables as a pandas table: caseys_by_quarter or caseys_by_category."""
    import pandas as pd
    return pd.read_csv(fetch(f"data/caseys/{name}.csv"), parse_dates=["quarter_end"])


def load_iowa():
    """One year of liquor orders from Iowa stores to the State, one row per product on each order."""
    import pandas as pd
    table = pd.read_parquet(fetch("data/iowa/iowa_store_orders.parquet"))
    print(f"Iowa orders ready: {len(table):,} rows, {table.shape[1]} columns.")
    return table


def load_documents(folder="reports"):
    """Casey's documents as plain text. folder is "reports" (annual and quarterly reports) or "results_releases"."""
    names = json.load(open(fetch("data/caseys/documents.json"), encoding="utf-8"))[folder]
    return {name: open(fetch(f"data/caseys/{folder}/{name}"), encoding="utf-8").read() for name in names}


# ----------------------------------------------------------------- checking answers
def numbers_in(text):
    """Every number written in a text. 4,173.3 and 4 173.3 (with a thin space) are both read as 4173.3."""
    text = re.sub(r"(?<=\d)[\u00a0\u2009\u202f](?=\d{3}(?!\d))", "", str(text))
    text = text.replace(",", "").replace("\u2212", "-").replace("\u202f", " ")
    return [float(n) for n in re.findall(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?", text)]


def check_answer(answer, number=None, tolerance=0.11, words=None, mistake=None):
    """True when the answer has the right number (or the right words) and not the number from a known mistake."""
    clean = lambda text: re.sub(r"[*_`]", "", str(text))      # bold marks do not change an answer
    plain = clean(answer)
    near = lambda target: any(abs(n - target) <= tolerance for n in numbers_in(plain))
    if number is None and not words and mistake is None:
        return False                                          # nothing to compare with
    if words and clean(words).lower() not in " ".join(plain.lower().split()):
        return False
    if mistake is not None and near(mistake):
        return False
    return number is None or near(number)


# ----------------------------------------------------------------- testing an agent (you build it in NB06)
def run_tests(tests, agent, times=2, show=False):
    """Ask every test question several times. agent is a function: question in, finished run out. Returns a pandas table.
    If the free service stays busy, the results collected so far are kept.

    Each test is a small dictionary, such as {"question": "...", "number": 20.2} or {"question": "...", "words": "NOT IN DATA"}.
    It can also hold "tolerance" and "mistake", the number that comes from a known error.
    """
    import pandas as pd
    rows = []
    for i, t in enumerate(tests, 1):
        for turn in range(1, times + 1):
            try:
                run = agent(t["question"])
            except RuntimeError as busy:
                if not rows:
                    raise
                print(f"Stopped at test {i}, run {turn}. The table holds the {len(rows)} runs before it. {busy}")
                return pd.DataFrame(rows)
            except Exception as error:
                run = {"answer": f"ERROR: {error}", "calls": 0, "read": 0, "written": 0, "seconds": 0}
            good = check_answer(run["answer"], t.get("number"), t.get("tolerance", 0.11), t.get("words"), t.get("mistake"))
            rows.append({"test": i, "run": turn, "correct": good, "calls": run["calls"], "tokens": run["read"] + run["written"],
                         "seconds": run.get("seconds", 0), "answer": run["answer"], "question": t["question"]})
            if show:
                print(f"Test {i}, run {turn}: {'correct' if good else 'not correct'}")
    return pd.DataFrame(rows)


def scorecard(results, name="Agent"):
    """Turn the table from run_tests into the four numbers a manager can read."""
    always = results.groupby("test")["correct"].all()
    right = int(results["correct"].sum())
    card = {"agent": name, "pass rate %": round(100 * results["correct"].mean(), 1),
            "tests always right": f"{int(always.sum())} of {len(always)}",
            "model calls per run": round(results["calls"].mean(), 1),
            "tokens per correct answer": round(results["tokens"].sum() / right) if right else None}
    return card


# ----------------------------------------------------------------- the Challenge of each class
def _key_stream(key, size):
    blocks = (hmac.new(key, i.to_bytes(8, "big"), hashlib.sha256).digest() for i in range(size // 32 + 1))
    return b"".join(blocks)[:size]


def _keys(code, salt):
    raw = hashlib.pbkdf2_hmac("sha256", code.strip().lower().encode(), salt, 120_000, dklen=64)
    return raw[:32], raw[32:]


def lock(data, code):
    """Lock bytes with a class code."""
    salt = os.urandom(16)
    k1, k2 = _keys(code, salt)
    packed = zlib.compress(data, 9)
    body = bytes(a ^ b for a, b in zip(packed, _key_stream(k1, len(packed))))
    return salt + hmac.new(k2, body, hashlib.sha256).digest() + body


def unlock(blob, code):
    salt, tag, body = blob[:16], blob[16:48], blob[48:]
    k1, k2 = _keys(code, salt)
    if not hmac.compare_digest(tag, hmac.new(k2, body, hashlib.sha256).digest()):
        raise ValueError("wrong code")
    return zlib.decompress(bytes(a ^ b for a, b in zip(body, _key_stream(k1, len(body)))))


class Challenge:
    """The hidden questions of one class. Use .questions, .check(number, answer), and .files."""

    def __init__(self, pack):
        self.title, self._items = pack.get("title", ""), pack.get("questions", [])
        self.questions = [q["question"] for q in self._items]
        self.files = pack.get("files", {})
        self.notes = pack.get("notes", "")
        self.passed = {}

    def __bool__(self):
        return bool(self._items or self.files)

    def check(self, i, answer):
        """Check the answer to question i (the first question is 1)."""
        item = self._items[i - 1]
        good = check_answer(answer, item.get("number"), item.get("tolerance", 0.11), item.get("words"), item.get("mistake"))
        self.passed[i] = good
        print(f"Question {i}:", "correct" if good else "not correct")
        return good

    def score(self):
        print(f"Challenge: {sum(self.passed.values())} of {len(self._items)} correct")

    def table(self, name):
        """One of the Challenge's data files as a pandas table."""
        import pandas as pd
        return pd.read_csv(io.StringIO(self.files[name]))


def open_challenge(name, code):
    """Open the Challenge of a class. The class code is shown on the screen during class."""
    if not code.strip():
        print("Type the class code between the quotes, then run this cell again.")
        return Challenge({})
    blob = open(fetch(f"challenges/{name}.bin"), "rb").read()
    try:
        challenge = Challenge(json.loads(unlock(blob, code).decode()))
    except ValueError:
        print("This is not the code for this Challenge. Check the spelling and run the cell again.")
        return Challenge({})
    print(challenge.title)
    if challenge.notes:
        print(challenge.notes)
    for i, q in enumerate(challenge.questions, 1):
        print(f"  {i}. {q}")
    return challenge


# ----------------------------------------------------------------- a Python tool (you build it in NB03)
def python_tool(description=None, **tables):
    """A tool that runs Python code on the tables you give it. Everything the code prints goes back to the agent."""
    import ast, contextlib, threading, traceback
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    room = {"pd": pd, "np": np, "plt": plt, **{name: table.copy() for name, table in tables.items()}}
    one_at_a_time = threading.Lock()                                         # some frameworks call a tool twice at the same moment

    def run_python(code):
        with one_at_a_time:
            return work(code)

    def work(code):
        screen = io.StringIO()
        try:
            code = re.sub(r"^\s*```(?:python)?\s*\n|\n\s*```\s*$", "", str(code))    # some models wrap the code in a box
            lines = ast.parse(code)
            last = lines.body.pop() if lines.body and isinstance(lines.body[-1], ast.Expr) else None
            with contextlib.redirect_stdout(screen):
                exec(compile(lines, "agent_code", "exec"), room)
                if last is not None:                                         # show the last line, as a notebook does
                    value = eval(compile(ast.Expression(last.value), "agent_code", "eval"), room)
                    if value is not None:
                        print(value)
            if plt.get_fignums():
                plt.show()
        except Exception as error:
            screen.write("ERROR: " + traceback.format_exc().strip().splitlines()[-1])
            if tables and (isinstance(error, (FileNotFoundError, NameError)) or "no such table" in str(error)):
                screen.write("\nThere is no file or database to read. Already loaded and ready to use: " + ", ".join(tables) + ".")
        text = screen.getvalue().strip()
        if len(text) > 4000:
            text = text[:4000] + "\n(cut here: the output is too long. Print less.)"
        return text or "The code ran but printed nothing. Use print() to see a result."

    about = description or ("Runs Python code and returns what it prints. pandas is pd, numpy is np, matplotlib is plt. "
                            "Tables ready to use: " + ", ".join(tables) + ".")
    return Tool("run_python", about, {"code": "Python code. Print every result you need to see."}, run_python)


# ----------------------------------------------------------------- a searchable library of documents (you build it in NB04)
class Library:
    """Documents cut into short passages, each with a name such as 2026-10-31_10-Q#12, and a search over them."""

    def __init__(self, documents, words=170):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.passages = {}
        for name, text in documents.items():
            short, number, box = name.rsplit(".", 1)[0], 1, []
            for paragraph in re.split(r"\n\s*\n", text):
                box += paragraph.split()
                while len(box) >= words:
                    self.passages[f"{short}#{number}"], box, number = " ".join(box[:words]), box[words - 30:], number + 1
            if box:
                self.passages[f"{short}#{number}"] = " ".join(box)
        self.names = list(self.passages)
        self._reader = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self._map = self._reader.fit_transform(self.passages.values())

    def search(self, query, k=4):
        """The k passages that share the most important words with the query."""
        scores = (self._map @ self._reader.transform([str(query)]).T).toarray().ravel()
        best = [i for i in scores.argsort()[::-1][:int(k)] if scores[i] > 0]
        if not best:
            return "No passage matches these words. Try other words."
        return "\n\n".join(f"[{self.names[i]}] {self.passages[self.names[i]]}" for i in best)

    def tool(self, description=None):
        about = description or ("Searches the documents and returns the best passages. Each passage starts with its name in brackets. "
                                "Documents: " + ", ".join(sorted({n.split("#")[0] for n in self.names})) + ".")
        return Tool("search_documents", about, {"query": "The words to look for"}, self.search)


# ----------------------------------------------------------------- the forecast envelope (NB05) and the framework link (NB03)
def open_envelope():
    """The real result of the quarter after the end of the course data, once Casey's has published it."""
    if os.path.exists("course_files/data/caseys/next_quarter.json"):
        os.remove("course_files/data/caseys/next_quarter.json")              # always look for the newest copy
    real = json.load(open(fetch("data/caseys/next_quarter.json"), encoding="utf-8"))
    if not real.get("published"):
        print("The envelope is still sealed: the course data do not have this quarter yet. Keep your forecast, and come back to check it.")
        return None
    print(f"{real['label']}: gross profit ${real['gross_profit_millions']:,.0f} million, fuel gallons {real['fuel_gallons_millions']:,.0f} million.")
    return real


def langchain_model():
    """The model you chose, ready for the LangChain framework. It returns None when you use the saved runs."""
    if STATE["client"] is None:
        print("The framework example needs a live model. Choose one in the setup section.")
        return None
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=STATE["model"], base_url=str(STATE["client"].base_url), api_key=STATE["client"].api_key,
                      timeout=120, max_retries=2, use_responses_api=False)


# ----------------------------------------------------------------- MCP: the common plug for tools
def connect_mcp(server_file):
    """Start an MCP server from a Python file and return its tools, ready for run_agent."""
    import asyncio, sys, threading
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def with_session(job):
        parameters = StdioServerParameters(command=sys.executable, args=[server_file], env=dict(os.environ))
        with open("mcp_server.log", "a") as log:
            async with stdio_client(parameters, errlog=log) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    return await job(session)

    def wait_for(job):
        """Run one job in its own thread, because a notebook already has a loop of its own."""
        box = {}

        def work():
            try:
                box["result"] = asyncio.run(with_session(job))
            except BaseException as error:
                box["error"] = error
        thread = threading.Thread(target=work)
        thread.start()
        thread.join()
        if "error" in box:
            raise RuntimeError(f"The MCP server did not answer: {box['error']}. See the file mcp_server.log.")
        return box["result"]

    def caller(name):
        def call(**inputs):
            answer = wait_for(lambda session: session.call_tool(name, inputs))
            return "\n".join(getattr(part, "text", "") for part in answer.content)
        return call

    tools = []
    for t in wait_for(lambda session: session.list_tools()).tools:
        schema = getattr(t, "inputSchema", None) or getattr(t, "input_schema", None) or {}
        fields = {k: v.get("description") or v.get("title") or k for k, v in schema.get("properties", {}).items()}
        tools.append(Tool(t.name, t.description or "", fields, caller(t.name)))
    print("Connected to the MCP server. Tools:", ", ".join(t.name for t in tools))
    return tools


__all__ = ["connect", "ask", "ask_model", "Tool", "run_agent", "show_trace", "fetch", "load_caseys", "run_sql", "caseys_table",
           "load_iowa", "load_documents", "numbers_in", "check_answer", "run_tests", "scorecard", "open_challenge", "python_tool", "Library",
           "open_envelope", "langchain_model", "connect_mcp", "RANDOM_SEED", "STATE"]
