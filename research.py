import os
import argparse
import requests
import time
import json
from urllib.parse import urlparse
from bs4 import BeautifulSoup
from ddgs import DDGS

# Config
OLLAMA_API_URL = "http://localhost:11434/api/generate"
MODELS = {
    "Reasoner": {
        "small": "lfm2.5-thinking:latest",
        "big":   "qwen3.5:9b",
        "options": {
            "temperature":  0.5
        }
    },
    "Summarizer": {
        "small": "qwen2.5:7b",
        "big":   "qwen2.5:14b",
        "options": {
            "temperature": 0.6,
            "num_predict": 3000
        }
    },
    "Writer": {
        "small": "gemma3:4b",
        "solid": "hf.co/LiquidAI/LFM2-8B-A1B-GGUF:latest",
        "big":   "gemma3:12b",
        "huge":  "gemma4:e4b",
        "options": {
            "temperature": 0.7
        }
    }
}
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
REQUEST_DELAY = 5                 # seconds between web requests
MAX_PAGES_PER_SEARCH = 3          # number of pages to fetch per search query
MAX_TOTAL_PAGES = 180             # absolute limit to avoid endless loops
MAX_CONTENT_CHARS = 15000         # need to bring out big guns if there is a lot of text
MAX_ITERATIONS = 6                # number of research cycles
OLLAMA_TIMEOUT = 1200             # time to wait for response

# Util Functions
def call_ollama(prompt, model, system_prompt=None, options=None, retries=2):
    """Send a prompt to Ollama."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "keep_alive": 0,
        "options": options
    }
    if system_prompt:
        payload["system"] = system_prompt
    for attempt in range(retries + 1):
        try:
            response = requests.post(OLLAMA_API_URL, json=payload, timeout=OLLAMA_TIMEOUT)
            response.raise_for_status()
            return response.json()["response"]
        except Exception as e:
            print(f"\033[93mOllama error\033[0m (attempt {attempt+1}/{retries+1}): {e}")
            if attempt < retries:
                time.sleep(5)
            else:
                return ""

def fetch_webpage(url):
    """
        Fetch and extract plain text from a URL.
    """
    try:
        headers = {"User-Agent": USER_AGENT}
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        # remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        text = soup.get_text(separator="\n")
        # clean up whitespace
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = "\n".join(chunk for chunk in chunks if chunk)
        # if len(text) > MAX_CONTENT_CHARS
        return text
    except Exception as e:
        print(f"\033[93mError\033[0m fetching {url}: {e}")
        return None

def search_web(query):
    """
    Use DuckDuckGo to get result URLs.
    """
    if not query or not isinstance(query, str):
        print(f"\033[93mInvalid search query\033[0m: {query}")
        return []
    
    urls = []
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            # ddgs.text() returns an iterator of dicts
            results = list(ddgs.text(query, safesearch="off", max_results=MAX_PAGES_PER_SEARCH))
            for r in results:
                if "href" in r:
                    urls.append(r["href"])
        return urls
    except Exception as e:
        print(f"\033[93mSearch error\033[0m for '{query}': {e}")
        return []

def summarize_content(content, topic, url):
    """
        Summarize the content of a webpage in the context of the research topic.
    """
    prompt = f"""
        You are a researcher. Summarize the following webpage content, taking only relevant information in the context of the research topic: "{topic}".

        Webpage URL: {url}

        Content:
        {content}

        Provide a concise summary highlighting only key facts, arguments, data points, and quotes. Be factual and neutral.
    """
    
    model = ""
    if len(content) > MAX_CONTENT_CHARS:
        model = MODELS["Summarizer"]["big"]
    else:
        model = MODELS["Summarizer"]["small"]
    
    return call_ollama(prompt=prompt, model=model, options=MODELS["Summarizer"]["options"])

# Main research class
class Researcher:
    def __init__(self, topic, output_type):
        self.topic = topic
        self.output_type = output_type   # "paper" or "findings"
        self.visited_urls = set()
        self.research_notes = []         # list of (url, summary)
        self.iteration = 0

    def run(self):
        """
            Execute the research loop.
        """
        print(f"Starting research on: \033[1m{self.topic}\033[0m")
        # Initial research plan
        search_queries = self._plan_research()
        print("\033[95mInitial search queries\033[0m:", search_queries)

        # search, summarize, evaluate gaps
        while self.iteration < MAX_ITERATIONS and len(self.visited_urls) < MAX_TOTAL_PAGES:
            print(f"\n--- \033[95mIteration {self.iteration+1}\033[0m ---")
            # searches for each query
            for query in search_queries:
                new_urls = self._search_and_summarize(query)
                if len(self.visited_urls) >= MAX_TOTAL_PAGES:
                    break
            # eval if research is sufficient
            gaps, new_queries = self._evaluate_gaps()
            if not gaps:
                print("\033[92mNo gaps found. Research is complete.\033[0m")
                break
            print("\033[93mGaps identified\033[0m:", gaps)
            print("\033[96mNew search queries\033[0m:", new_queries)
            search_queries = new_queries
            self.iteration += 1
            time.sleep(REQUEST_DELAY)   # be polite

        # gen final output
        print("\n\033[94mGenerating final output\033[0m...")
        output = self._generate_final_output()
        return output

    def _plan_research(self):
        """
            Generate a list of search queries using the reasoning model.
            Handles markdown code fences and malformed JSON.
        """
        prompt = f"""
            You are a researcher. You want to research the following topic: "{self.topic}".

            Generate a list of 3 to 5 specific search queries that would help gather comprehensive information on this topic. 
            The queries should cover different aspects or sub-topics.

            Return ONLY a JSON list of strings: ["query1", "query2", "query3"]
            Do NOT include any markdown formatting, backticks, or explanatory text.
        """
        response = call_ollama(prompt, model=MODELS["Reasoner"]["big"], options=MODELS["Reasoner"]["options"])
        
        if not response:
            print("\033[93mWARNING\033[0m: No response from Ollama. Using topic as fallback.")
            return [self.topic]
        
        # clean response: remove markdown code fences
        cleaned = response.strip()
        
        # remove triple backticks and any language specifier (e.g., ```json)
        if cleaned.startswith("```"):
            # find the first newline after the opening backticks
            first_newline = cleaned.find("\n")
            if first_newline != -1:
                cleaned = cleaned[first_newline+1:]  # remove the first line with ```
            # remove closing triple backticks
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()
        
        # try to parse as JSON
        queries = []
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                queries = parsed
        except json.JSONDecodeError:
            # fallback: try to extract quoted strings manually
            import re
            # find all strings inside double quotes
            matches = re.findall(r'"([^"]+)"', cleaned)
            if matches:
                queries = matches
            else:
                # last resort: split by newlines and clean
                lines = [line.strip().strip(",-[]").strip() for line in cleaned.split("\n") if line.strip()]
                queries = [line for line in lines if line and not line.startswith("[") and not line.startswith("]")]
        
        # filter out empty or too-short queries
        queries = [q.strip() for q in queries if isinstance(q, str) and len(q.strip()) > 3]
        
        # ultimate fallback
        if not queries:
            print("\033[93mWARNING\033[0m: Could not parse search queries. Using the original topic.")
            queries = [self.topic]
        
        print(f"Generated \033[92m{len(queries)}\033[0m queries: {queries}")
        return queries[:5]

    def _search_and_summarize(self, query):
        """
            Perform a web search for the query, fetch new pages, and summarize them.
        """
        print(f"\033[96mSearching\033[0m for: {query}")
        urls = search_web(query)
        new_urls = []
        for url in urls:
            if url in self.visited_urls:
                continue
            print(f"\033[92mFetching\033[0m: {url}")
            content = fetch_webpage(url)
            if content is None:
                continue
            print(f"\033[94mSummarizing\033[0m...")
            summary = summarize_content(content, self.topic, url)
            if summary:
                self.research_notes.append((url, summary))
                self.visited_urls.add(url)
                new_urls.append(url)
                print(f"\033[92mAdded\033[0m summary from: {url}")
            time.sleep(REQUEST_DELAY)   # be polite
        return new_urls

    def _evaluate_gaps(self):
        """
            Use a reasoning model to determine if the current research has gaps.
            Returns (gaps_description, list_of_new_search_queries)
        """
        # prep a combined summary of all research notes
        combined = f"Research topic: {self.topic}\n\n"
        for url, summary in self.research_notes:
            combined += f"Source: {url}\n{summary}\n\n"

        prompt = f"""
            You are a research analyst. Based on the collected research summaries below, evaluate if there are any significant gaps in the information.

            If gaps exist, describe them briefly and suggest 1-5 new search queries that would help fill those gaps. If no gaps exist, state "none".

            Research summaries:
            {combined}

            Return your response in the following format:
            GAPS: <description of gaps or "none">
            QUERIES: <comma-separated list of new search queries>
            Separate the search Queries with COMMAS.
        """
        
        model = ""
        if len(combined) > MAX_CONTENT_CHARS*3:
            model = MODELS["Reasoner"]["big"]
        else:
            model = MODELS["Reasoner"]["small"]

        response = call_ollama(prompt, model=model, options=MODELS["Reasoner"]["options"])
        # parse response
        gaps = "none"
        queries = []
        lines = response.split("\n")
        for line in lines:
            if line.startswith("GAPS:"):
                gaps = line[5:].strip()
            elif line.startswith("QUERIES:"):
                qs = line[8:].strip()
                if qs and qs.lower() != "none":
                    queries = [q.strip() for q in qs.split(",") if q.strip()]
        if gaps.lower() == "none":
            return None, []
        else:
            return gaps, queries

    def _sources_prune(self, sources):
        if len(self.visited_urls) > 30: # should filter out some sources
            system_prompt = f"You are an academic writer and researcher. Comb through sources and their summaries to decide which sources should be used when you write your paper on {self.topic}"
            prompt = f"""
                Ensure the following research summaries, are from reliable and reputable sources; 
                    in addition, their summaries should provide valuable and relevannt information that relates to the research topic "{self.topic}"
                If any source seems unreliable, or weak compared to other sources, remove it and its content.
                By the end, you should output a quality > quantity list of sources, containing only the most valuable and relevant information.
                Do NOT change any formatting.
                
                Research summaries:
                {sources}
                
                Now burn away a lot of the fat:
            """
            return call_ollama(prompt, model=MODELS["Reasoner"]["big"], system_prompt=system_prompt, options=MODELS["Reasoner"]["options"])
        elif len(self.visited_urls) >= 20:
            model = ""
            if len(sources) > MAX_CONTENT_CHARS*5:
                model = MODELS["Reasoner"]["big"]
            else:
                model = MODELS["Reasoner"]["small"]
            
            system_prompt = f"You are an academic writer and researcher. Comb through sources and their summaries to decide which sources should be used when you write your paper on {self.topic}"
            prompt = f"""
                Ensure the following research summaries, are from reliable sources and their summaries provide valuable information that relates to the research topic "{self.topic}"
                If any source seems unreliable or their content is weaker compared to other sources which explore similar topics, remove it and its content.
                By the end, you should output a revised list of sources containing only the most valuable and relevant information.
                Do NOT change any formatting.
                
                Research summaries:
                {sources}
                
                Now trim the fat:
            """
            return call_ollama(prompt, model=model, system_prompt=system_prompt, options=MODELS["Reasoner"]["options"])
        else:
            return sources

    def _paper_heading(self, sources, system_prompt):
        prompt = f"""
            Based on the following research summaries, write the abstraction for a formal research paper on the topic "{self.topic}". 
            Use clear headings, present a balanced view, and cite sources appropriately (by URL).
            
            Provide a concise and descriptive title for the paper. It should capture the core topic.
            The Abstract will be a single paragraph.
            - Include: Background/context (1 sentence), Problem statement or research gap (1 sentence), Key results or findings (1–2 sentences), Main conclusion or implication (1 sentence).
            - Do not use citations or undefined abbreviations.
            
            Only write the abstraction to the paper.

            Research summaries:
            {sources}

            Now write the abstraction:
        """
        model = ""
        if len(self.visited_urls) > 30:
            model = MODELS["Writer"]["big"]
        elif len(self.visited_urls) >= 20:
            model = MODELS["Writer"]["solid"]
        else:
            model = MODELS["Writer"]["small"]
        return call_ollama(prompt, model=model, system_prompt=system_prompt, options=MODELS["Writer"]["options"])

    def _paper_introduction(self, sources, abstract, system_prompt):
        prompt = f"""
            Based on the following research summaries and the abstract, write the introduction for a formal research paper on the topic "{self.topic}". 
            Use clear headings, present a balanced view, and cite sources appropriately (by URL).
            
            The introduction should contain: 
            - the broad context and importance of the research topic.
            - any unresolved issues
            - statement of the paper’s contribution or objective.
            - outline of the paper’s structure (e.g., “Section 2 reviews related work, Section 3 presents our method, …”).
            
            Only write the introduction to the paper.

            Research summaries:
            {sources}
            
            Abstract:
            {abstract}

            Now write the introduction:
        """
        model = ""
        if len(self.visited_urls) > 30:
            model = MODELS["Writer"]["huge"]
        elif len(self.visited_urls) >= 20:
            model = MODELS["Writer"]["big"]
        else:
            model = MODELS["Writer"]["solid"]
        return call_ollama(prompt, model=model, system_prompt=system_prompt, options=MODELS["Writer"]["options"])

    def _paper_body(self, sources, abstract, intro, system_prompt):
        prompt = f"""
            Based on the following research summaries and the introduction, write the body for a formal research paper on the topic "{self.topic}". 
            Use clear headings, present a balanced view, and cite sources appropriately (by URL).
            
            The body should contain: 
            - main findings
            - unexpected findings or limitations
            - broader implications (theoretical, practical, ethical)
            
            Only write the body of the paper.

            Research summaries:
            {sources}
            
            Abstract:
            {abstract}
            
            Intro:
            {intro}

            Now write the body paragraphs:
        """
        model = ""
        if len(self.visited_urls) >= 20:
            model = MODELS["Writer"]["huge"]
        else:
            model = MODELS["Writer"]["big"]
        return call_ollama(prompt, model=model, system_prompt=system_prompt, options=MODELS["Writer"]["options"])

    def _paper_conclusion(self, intro, body, system_prompt):
        prompt = f"""
            Based on the following introduction and body paragraphs, write the body for a formal research paper on the topic "{self.topic}". 
            Use clear headings, present a balanced view, and cite sources appropriately (by URL).
            
            The conclusion should contain: 
            - the problem, main contribution, and key findings (no new information).
            - a strong closer regarding the significance of the research and paper.
            
            Only write the conclusion of the paper.
            
            Intro:
            {intro}
            
            Body:
            {body}

            Now write the conclusion:
        """
        model = ""
        if len(self.visited_urls) > 30:
            model = MODELS["Writer"]["huge"]
        elif len(self.visited_urls) >= 20:
            model = MODELS["Writer"]["big"]
        else:
            model = MODELS["Writer"]["solid"]
        return call_ollama(prompt, model=model, system_prompt=system_prompt, options=MODELS["Writer"]["options"])

    def _generate_final_output(self):
        """
            Generate a final paper or key findings.
        """
        combined = f"Research topic: {self.topic}\n\n"
        for url, summary in self.research_notes:
            combined += f"Source: {url}\n{summary}\n\n"

        if self.output_type == "paper":
            # create system prompt -> AI should WANT to write the paper
            system_prompt = f"You are an academic writer and researcher. Produce a well-structured research paper on {self.topic}; you are very knowledgeable and passionate about this topic."
            # prune sources to only the best of them
            pruned = self._sources_prune(combined)
            repruned = self._sources_prune(pruned)
            # write the paper
            heading = self._paper_heading(pruned, system_prompt)                # create title and abstract for the paper
            intro   = self._paper_introduction(pruned, heading, system_prompt)  # create introduction paragraph(s)
            body    = self._paper_body(repruned, heading, intro, system_prompt) # create body paragraphs
            ending  = self._paper_conclusion(intro, body, system_prompt)        # create conclusion paragraph
            # build the paper
            return f"""
                {heading}
                
                {intro}
                
                {body}
                
                {ending}
            """
        else:  # findings
            system_prompt = "You are explaining a topic to your friend. Summarize the key findings."
            prompt = f"""
                Based on the following research summaries, extract and list the key findings for the topic "{self.topic}". 
                Present them in bullet points or short paragraphs, focusing on the most important facts and insights.

                Research summaries:
                {combined}

                Key findings:
            """
            return call_ollama(prompt, model=MODELS["Writer"]["solid"], system_prompt=system_prompt, options=MODELS["Writer"]["options"])

# Main entry point
def main():
    parser = argparse.ArgumentParser(description="Research assistant using Ollama")
    parser.add_argument("topic", help="The research topic")
    parser.add_argument("--output", choices=["paper", "findings"], default="paper", help="Output type: formal paper or key findings")
    args = parser.parse_args()

    researcher = Researcher(args.topic, args.output)
    result = researcher.run()
    print("\n" + "="*60)
    print("RESEARCH OUTPUT")
    print("="*60)
    print(result)

if __name__ == "__main__":
    main()