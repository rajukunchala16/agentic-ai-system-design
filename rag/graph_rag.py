import argparse
import os
import re
from pathlib import Path
from dotenv import load_dotenv


load_dotenv()


from langchain_groq import ChatGroq
import networkx as nx
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field




PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CODEBASE = PROJECT_ROOT / "sample_project"


CODE_EXTENSIONS = {".py", ".ts", ".js", ".java", ".go", ".rs", ".md"}
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".mypy_cache", ".ruff_cache"}




# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class CodeRelationship(BaseModel):
   subject: str = Field(description="Class, function, module, or file path")
   predicate: str = Field(
       description="Relationship type (e.g., DEFINES, IMPORTS, USES, CALLS, DEPENDS_ON, INHERITS_FROM)"
   )
   obj: str = Field(description="Target class, function, module, or file path")




class GraphDocument(BaseModel):
   relationships: list[CodeRelationship] = Field(description="All code relationships extracted from the source file")




class Entities(BaseModel):
   names: list[str] = Field(
       description="Code entities in the query: class names, function names, modules, file paths"
   )




class LocalStructuredExtractor:
   def __init__(self, extraction_type: str):
       self.extraction_type = extraction_type

   def invoke(self, payload: dict) -> dict:
       content = payload["messages"][0]["content"]
       if self.extraction_type == "relationships":
           if content.startswith("File: "):
               lines = content.splitlines()
               rel_path = lines[0].replace("File: ", "", 1).strip()
               body = "\n".join(lines[1:])
           else:
               rel_path = "unknown"
               body = content
           return {"structured_response": GraphDocument(relationships=extract_relationships_from_text(rel_path, body))}

       if self.extraction_type == "entities":
           return {"structured_response": Entities(names=extract_entities_from_text(content))}

       raise ValueError(f"Unsupported extractor type: {self.extraction_type}")


def extract_relationships_from_text(rel_path: str, content: str) -> list[CodeRelationship]:
   relationships: list[CodeRelationship] = []
   seen: set[tuple[str, str, str]] = set()

   for match in re.finditer(r"^\s*(?:from\s+([A-Za-z0-9_.]+)\s+import|import\s+([A-Za-z0-9_.]+))", content, re.MULTILINE):
       module = match.group(1) or match.group(2)
       relationship = CodeRelationship(subject=rel_path, predicate="IMPORTS", obj=module)
       key = (relationship.subject, relationship.predicate, relationship.obj)
       if key not in seen:
           seen.add(key)
           relationships.append(relationship)

   for match in re.finditer(r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)", content, re.MULTILINE):
       relationship = CodeRelationship(subject=rel_path, predicate="DEFINES", obj=match.group(1))
       key = (relationship.subject, relationship.predicate, relationship.obj)
       if key not in seen:
           seen.add(key)
           relationships.append(relationship)

   for match in re.finditer(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)", content, re.MULTILINE):
       relationship = CodeRelationship(subject=rel_path, predicate="DEFINES", obj=match.group(1))
       key = (relationship.subject, relationship.predicate, relationship.obj)
       if key not in seen:
           seen.add(key)
           relationships.append(relationship)

   return relationships


def extract_entities_from_text(text: str) -> list[str]:
   tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", text)
   stop_words = {
       "the", "and", "or", "for", "with", "from", "into", "this", "that", "what", "which",
       "when", "where", "show", "tell", "about", "use", "using", "does", "do", "can", "you",
       "me", "file", "files", "context", "question", "answer", "class", "def", "import", "return"
   }
   entities: list[str] = []
   for token in tokens:
       normalized = token.lower()
       if len(token) < 2 or normalized in stop_words:
           continue
       if token not in entities:
           entities.append(token)
   return entities[:12]


def answer_from_context(context: str, question: str) -> str:
   if "No relevant graph data found." in context:
       return "I could not find relevant code context for that question."

   question_terms = [
       term for term in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", question.lower())
       if term not in {"what", "which", "where", "when", "show", "tell", "about", "the", "a", "an", "and", "or", "from", "for", "to", "in", "on", "with", "does", "do", "can", "you", "me", "of"}
   ]
   if not question_terms:
       return context

   matches = []
   for line in context.splitlines():
       lowered = line.lower()
       if any(term in lowered for term in question_terms):
           matches.append(line)

   if matches:
       return "Context summary:\n" + "\n".join(matches[:5])
   return "I found some related graph context, but not enough to answer confidently.\n" + context


# ---------------------------------------------------------------------------
# 1. LOAD
# ---------------------------------------------------------------------------


def load_codebase(root: Path) -> list[tuple[str, str]]:
   root = root.resolve()
   if not root.is_dir():
       raise FileNotFoundError(f"Codebase path does not exist: {root}")
   files = []
   for path in sorted(root.rglob("*")):
       if not path.is_file():
           continue
       if path.suffix.lower() not in CODE_EXTENSIONS:
           continue
       if any(part in SKIP_DIRS for part in path.parts):
           continue
       files.append((str(path.relative_to(root)), path.read_text(encoding="utf-8")))
   return files




# ---------------------------------------------------------------------------
# 2. EXTRACT RELATIONSHIPS & BUILD GRAPH
# ---------------------------------------------------------------------------


def extract_relationships(relationship_extractor, files: list[tuple[str, str]]) -> list[CodeRelationship]:
   relationships = []
   for rel_path, content in files:
       try:
           result = relationship_extractor.invoke(
               {"messages": [{"role": "user", "content": f"File: {rel_path}\n\n{content}"}]}
           )
       except Exception:
           fallback_extractor = LocalStructuredExtractor("relationships")
           result = fallback_extractor.invoke(
               {"messages": [{"role": "user", "content": f"File: {rel_path}\n\n{content}"}]}
           )
       relationships.extend(result["structured_response"].relationships)
   return relationships




def build_graph(relationships: list[CodeRelationship]) -> nx.DiGraph:
   graph = nx.DiGraph()
   for r in relationships:
       graph.add_edge(r.subject.strip(), r.obj.strip(), relation=r.predicate)
   return graph




# ---------------------------------------------------------------------------
# 3. RETRIEVE
# ---------------------------------------------------------------------------


def match_nodes(graph: nx.DiGraph, entity: str) -> list[str]:
   needle = entity.strip().lower()
   return [node for node in graph.nodes() if needle in node.lower() or node.lower() in needle]




def graph_retrieve(graph: nx.DiGraph, entity_extractor, query: str, depth: int = 2) -> str:
   try:
       result = entity_extractor.invoke({"messages": [{"role": "user", "content": query}]})
       entities = result["structured_response"].names
   except Exception:
       entities = extract_entities_from_text(query)


   relationships = []
   for entity in entities:
       for node in match_nodes(graph, entity):
           neighbourhood = nx.ego_graph(graph, node, radius=depth, undirected=True)
           for source, target, data in neighbourhood.edges(data=True):
               relationships.append(f"{source} -[{data['relation']}]-> {target}")


   if not relationships:
       return "No relevant graph data found."
   return "Knowledge Graph context:\n" + "\n".join(sorted(set(relationships)))






# ---------------------------------------------------------------------------
# 4. MAIN
# ---------------------------------------------------------------------------


if __name__ == "__main__":
   parser = argparse.ArgumentParser(description="GraphRAG demo — answer questions about a codebase using a knowledge graph.")
   parser.add_argument("--repo", type=Path, default=DEFAULT_CODEBASE)
   parser.add_argument("--depth", type=int, default=2, help="Graph neighbourhood radius (default: 2)")
   args = parser.parse_args()




   files = load_codebase(args.repo.resolve())
   if not files:
       raise SystemExit(f"No source files found under {args.repo}")
  


   use_local_fallback = not os.getenv("GROQ_API_KEY") and not os.getenv("OPENAI_API_KEY")

   if use_local_fallback:
       print("No provider API key detected — using local code-structure extraction.")
       relationship_extractor = LocalStructuredExtractor("relationships")
       entity_extractor = LocalStructuredExtractor("entities")
       qa_agent = None
   else:
       llm = ChatGroq(model="qwen/qwen3-32b", temperature=0) if os.getenv("GROQ_API_KEY") else ChatOpenAI(model="gpt-4o-mini", temperature=0)

       relationship_extractor = create_agent(
           model=llm,
           tools=[],
           response_format=GraphDocument,
           system_prompt=(
               "Extract code relationships from the source file as (subject, predicate, object) facts.\n"
               "Use ALL_CAPS predicates such as: DEFINES, IMPORTS, USES, CALLS, DEPENDS_ON, "
               "INHERITS_FROM, IMPLEMENTS, VALIDATES, SENDS_TO, CONFIGURES.\n"
               "Subjects and objects should be class names, function names, module paths, or file paths.\n"
               "Capture imports, constructor dependencies, method calls, and cross-module relationships.\n"
               "Be consistent: use the same name for the same class or module across relationships."
           ),
       )

       entity_extractor = create_agent(
           model=llm,
           tools=[],
           response_format=Entities,
           system_prompt="Extract code-related entities from the user message: class names, function names, module names, and file paths.",
       )

       qa_agent = create_agent(
           model=llm,
           tools=[],
           system_prompt=(
               "You are a codebase assistant. Answer ONLY from the context provided in the user message. "
               "Reference specific classes, files, and relationships when possible. "
               "If you cannot answer from context, say so."
           ),
       )



   print(f"Loaded {len(files)} files — extracting knowledge graph...")
   relationships = extract_relationships(relationship_extractor, files)




   graph = build_graph(relationships)
   print(f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")


   print("\nKNOWLEDGE GRAPH — All extracted relationships:")
   for source, target, data in sorted(graph.edges(data=True)):
       print(f"  {source:35s} -[{data['relation']:20s}]-> {target}")




   print("\nReady. Ask your question. Type 'exit' to quit.")
   while True:
       question = input("\nYou: ").strip()
       if not question or question.lower() in ("exit", "quit"):
           break


       context = graph_retrieve(graph, entity_extractor, question, depth=args.depth)
       if qa_agent is None:
           print(f"Agent: {answer_from_context(context, question)}")
       else:
           try:
               for step in qa_agent.stream(
                   {"messages": [{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]},
                   stream_mode="values",
               ):
                   last_msg = step["messages"][-1]
                   if not getattr(last_msg, "tool_calls", None):
                       print(f"Agent: {last_msg.content}")
           except Exception:
               print(f"Agent: {answer_from_context(context, question)}")


