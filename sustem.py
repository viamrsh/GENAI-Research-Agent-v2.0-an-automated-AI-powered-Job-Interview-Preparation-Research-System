# ============================================================
# Enhanced GENAI Research Agent v2.0
# Saves outputs to: /content/drive/MyDrive/int
# ============================================================

# ---------- Installations ----------
%pip -q install duckduckgo_search==6.2.6 nltk==3.9.1 beautifulsoup4==4.12.3

import os
import re
import json
import time
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict
from collections import Counter
from datetime import datetime
from pathlib import Path

import nltk
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords
from nltk.tokenize import wordpunct_tokenize

from duckduckgo_search import DDGS
from bs4 import BeautifulSoup

# ---------- Setup Logging ----------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ---------- Configuration ----------
CONFIG = {
    "enable_web_search": False,  # Set to False to skip web search and use defaults only
    "search_max_results": 8,
    "search_timeout_sec": 20,
    "search_max_retries": 2,
    "search_base_delay": 5,
    "cache_enabled": True,
    "cache_expiry_days": 7
}

# ---------- Mount Drive ----------
from google.colab import drive
drive.mount('/content/drive', force_remount=True)

SAVE_DIR = Path("/content/drive/MyDrive/int")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

CACHE_DIR = SAVE_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)

# ---------- Enhanced Utilities ----------
STOP = set(stopwords.words('english'))
WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-\+\.#/]*")

def clean_text(txt: str) -> str:
    """Clean HTML and normalize whitespace."""
    if not txt:
        return ""
    txt = BeautifulSoup(txt, "html.parser").get_text(" ")
    txt = re.sub(r"\s+", " ", txt)
    return txt.strip()

def tokens(txt: str) -> List[str]:
    """Extract valid word tokens."""
    return [w.lower() for w in wordpunct_tokenize(txt) if WORD_RE.fullmatch(w)]

def ngrams(words: List[str], n: int) -> List[str]:
    """Generate n-grams from word list."""
    if len(words) < n:
        return []
    return [" ".join(words[i:i+n]) for i in range(len(words)-n+1)]

def soft_contains(text: str, keywords: List[str]) -> bool:
    """Check if any keyword appears in text (case-insensitive)."""
    if not text or not keywords:
        return False
    text_lower = text.lower()
    return any(k.lower() in text_lower for k in keywords)

def validate_input(company: str, role: str, jd_text: str) -> Tuple[bool, str]:
    """Validate input parameters."""
    if not company or not company.strip():
        return False, "Company name cannot be empty"
    if not role or not role.strip():
        return False, "Role name cannot be empty"
    if not jd_text or len(jd_text.strip()) < 50:
        return False, "Job description is too short (minimum 50 characters)"
    return True, ""

# ---------- Knowledge Bases (Enhanced) ----------
SKILL_ALIAS = {
    "data structures": ["data structure", "data structures", "ds"],
    "algorithms": ["algorithm", "algorithms", "algo", "time complexity", "space complexity"],
    "os": ["operating systems", "os", "process", "thread", "scheduling", "memory management"],
    "dbms": ["dbms", "database", "sql", "postgres", "mysql", "indexes", "normalization", "rdbms"],
    "networks": ["computer networks", "tcp/ip", "http", "https", "dns", "load balancer", "cdn"],
    "python": ["python", "python3", "py"],
    "java": ["java", "jvm", "spring"],
    "c++": ["c++", "cpp"],
    "javascript": ["javascript", "node.js", "nodejs", "typescript", "ts"],
    "go": ["golang", "go"],
    "rust": ["rust"],
    "backend": ["backend", "server-side", "microservices", "spring boot"],
    "rest apis": ["rest", "restful", "api", "apis"],
    "graphql": ["graphql", "gql"],
    "system design": ["system design", "low level design", "lld", "high level design", "hld",
                      "scalability", "distributed systems", "event driven"],
    "message queues": ["kafka", "rabbitmq", "sqs", "pub/sub", "message queue"],
    "caching": ["redis", "memcached", "cache", "caching"],
    "cloud": ["aws", "gcp", "azure", "cloud"],
    "containers": ["docker", "kubernetes", "k8s", "container", "containerization"],
    "ci/cd": ["ci/cd", "jenkins", "github actions", "gitlab ci", "continuous integration"],
    "ml": ["machine learning", "ml", "sklearn", "pytorch", "tensorflow", "xgboost", "deep learning"],
    "data engineering": ["spark", "hadoop", "airflow", "etl", "data pipeline"],
    "frontend": ["frontend", "react", "vue", "angular", "redux", "vite", "webpack"],
    "testing": ["testing", "unit test", "integration test", "tdd", "jest", "pytest"],
    "security": ["security", "authentication", "authorization", "oauth", "jwt"],
    "monitoring": ["monitoring", "logging", "prometheus", "grafana", "elk"],
    "behavioral": ["communication", "leadership", "ownership", "culture", "stakeholder"],
}

TOPIC_MAP = {
    "rest apis": "Backend Development",
    "backend": "Backend Development",
    "graphql": "Backend Development",
    "system design": "System Design",
    "message queues": "System Design",
    "caching": "System Design",
    "cloud": "Cloud/DevOps",
    "containers": "Cloud/DevOps",
    "ci/cd": "Cloud/DevOps",
    "monitoring": "Cloud/DevOps",
    "dbms": "Databases",
    "networks": "Computer Networks",
    "os": "Operating Systems",
    "data structures": "DSA",
    "algorithms": "DSA",
    "python": "Language: Python",
    "java": "Language: Java",
    "c++": "Language: C++",
    "javascript": "Language: JavaScript",
    "go": "Language: Go",
    "rust": "Language: Rust",
    "ml": "Machine Learning",
    "data engineering": "Data Engineering",
    "frontend": "Frontend Engineering",
    "testing": "Testing/QA",
    "security": "Security",
    "behavioral": "Behavioral"
}

ROUND_KEYWORDS = {
    "OA/MCQ/Aptitude": ["oa", "online assessment", "aptitude", "mcq", "quiz", "coding test (online)", "hackerrank", "codility"],
    "Coding": ["coding", "code", "leetcode", "whiteboard", "dsa round", "programming"],
    "Technical Interview": ["technical round", "tech interview", "engineer interview", "pair programming", "technical discussion"],
    "System Design": ["system design", "hld", "lld", "architecture", "design interview", "scalability"],
    "Managerial": ["managerial", "bar raiser", "lead interview", "hiring manager"],
    "HR": ["hr", "behavioral", "culture", "values", "culture fit"],
}

COMPANY_DIFFICULTY_HINT = {
    "google": "Hard", "amazon": "Hard", "meta": "Hard", "facebook": "Hard",
    "microsoft": "Hard", "apple": "Hard", "uber": "Hard", "airbnb": "Hard",
    "netflix": "Hard", "adobe": "Hard", "salesforce": "Hard",
    "oracle": "Medium", "linkedin": "Medium", "twitter": "Medium",
    "tcs": "Medium", "infosys": "Medium", "wipro": "Medium", "cognizant": "Medium",
    "startup": "Medium", "startups": "Medium"
}

# ---------- Agent: JD Parser ----------
@dataclass
class JDParserAgent:
    """Parses job descriptions to extract skills, topics, and responsibilities."""

    def parse(self, role: str, jd_text: str) -> Dict[str, Any]:
        """
        Parse job description and extract structured information.

        Args:
            role: Job role/title
            jd_text: Job description text

        Returns:
            Dict containing parsed information
        """
        try:
            logger.info(f"Parsing JD for role: {role}")
            raw = clean_text(jd_text)

            if not raw:
                logger.warning("Empty JD after cleaning")
                return self._empty_result()

            # Tokenize and count
            toks = [t for t in tokens(raw) if t not in STOP and len(t) > 2]
            uni = Counter(toks)

            # Match skills
            found_keys = set()
            for key, aliases in SKILL_ALIAS.items():
                if any(soft_contains(raw, [a]) for a in aliases):
                    found_keys.add(key)

            logger.info(f"Found {len(found_keys)} skills: {sorted(found_keys)}")

            # Extract responsibilities
            responsibilities = self._extract_responsibilities(raw)

            # Map to topics
            topics = list(dict.fromkeys(TOPIC_MAP[k] for k in found_keys if k in TOPIC_MAP))

            # Calculate complexity score
            advanced_hits = sum(1 for k in found_keys if k in {
                "system design", "cloud", "containers", "message queues",
                "caching", "networks", "ml", "security"
            })
            dsa_hits = sum(1 for k in found_keys if k in {"data structures", "algorithms"})
            base_score = advanced_hits * 2 + dsa_hits + min(3, len(topics))

            return {
                "tokens_top": uni.most_common(20),
                "skills_matched": sorted(found_keys),
                "topics": topics,
                "responsibilities": responsibilities,
                "complexity_score": base_score,
                "total_skills": len(found_keys),
                "jd_length": len(raw)
            }

        except Exception as e:
            logger.error(f"Error parsing JD: {e}", exc_info=True)
            return self._empty_result()

    def _extract_responsibilities(self, raw: str) -> List[str]:
        """Extract responsibility bullets from JD text."""
        resp_patterns = [
            r"(?:responsib(?:ility|ilities|le)\s*(?:include|includes|will include|:)\s*)(.+?)(?:requirements|qualifications|skills|what we|$)",
            r"(?:you will\s*)(.+?)(?:requirements|qualifications|skills|what we|$)",
            r"(?:key responsibilities\s*:?\s*)(.+?)(?:requirements|qualifications|skills|$)",
        ]

        responsibilities = []
        for pat in resp_patterns:
            m = re.search(pat, raw, flags=re.I | re.S)
            if m:
                seg = m.group(1)
                # Split on common bullet separators
                bullets = re.split(r"[\n;•\-]\s*", seg)
                for b in bullets:
                    clean_b = b.strip(" -•").strip()
                    if 10 <= len(clean_b) <= 200 and len(clean_b.split()) >= 3:
                        responsibilities.append(clean_b)

        # Deduplicate while preserving order
        seen = set()
        dedup = []
        for r in responsibilities:
            r_lower = r.lower()
            if r_lower not in seen:
                seen.add(r_lower)
                dedup.append(r)

        return dedup[:12]

    def _empty_result(self) -> Dict[str, Any]:
        """Return empty result structure."""
        return {
            "tokens_top": [],
            "skills_matched": [],
            "topics": [],
            "responsibilities": [],
            "complexity_score": 0,
            "total_skills": 0,
            "jd_length": 0
        }

# ---------- Agent: Interview Process ----------
@dataclass
class InterviewProcessAgent:
    """Infers interview process using web search."""

    max_results: int = CONFIG["search_max_results"]
    timeout_sec: int = CONFIG["search_timeout_sec"]
    cache_enabled: bool = CONFIG["cache_enabled"]
    max_retries: int = CONFIG["search_max_retries"]
    base_delay: int = CONFIG["search_base_delay"]
    enable_search: bool = CONFIG["enable_web_search"]

    def _get_cache_key(self, company: str, role: str) -> str:
        """Generate cache key for search results."""
        clean_company = re.sub(r'[^a-z0-9]+', '_', company.lower())
        clean_role = re.sub(r'[^a-z0-9]+', '_', role.lower())
        return f"{clean_company}_{clean_role}"

    def _load_cache(self, cache_key: str) -> Optional[List[Dict[str, str]]]:
        """Load cached search results."""
        cache_file = CACHE_DIR / f"{cache_key}.json"
        if cache_file.exists():
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # Check if cache is less than 7 days old
                    cached_time = datetime.fromisoformat(data['timestamp'])
                    age_days = (datetime.now() - cached_time).days
                    if age_days < 7:
                        logger.info(f"✓ Using cached results (age: {age_days} days)")
                        return data['results']
                    else:
                        logger.info(f"Cache expired (age: {age_days} days)")
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}")
        return None

    def _save_cache(self, cache_key: str, results: List[Dict[str, str]]):
        """Save search results to cache."""
        cache_file = CACHE_DIR / f"{cache_key}.json"
        try:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'timestamp': datetime.now().isoformat(),
                    'results': results
                }, f, indent=2)
            logger.info("✓ Saved results to cache")
        except Exception as e:
            logger.warning(f"Failed to save cache: {e}")

    def _search_with_retry(self, query: str, attempt: int = 1) -> List[Dict[str, str]]:
        """Perform DuckDuckGo search with exponential backoff retry."""
        results = []

        try:
            logger.info(f"🔍 Search attempt {attempt}/{self.max_retries}: {query[:60]}...")

            # Use longer timeout and less aggressive settings
            with DDGS(timeout=self.timeout_sec) as ddgs:
                for r in ddgs.text(
                    query,
                    max_results=self.max_results,
                    safesearch="moderate"
                ):
                    results.append({
                        "title": r.get("title", ""),
                        "href": r.get("href", ""),
                        "body": r.get("body", "")
                    })

            if results:
                logger.info(f"✓ Found {len(results)} results")
            else:
                logger.warning("⚠ No results found")

            # Exponential backoff: wait longer between successful requests
            delay = self.base_delay * attempt
            logger.info(f"⏳ Waiting {delay}s before next request...")
            time.sleep(delay)

            return results

        except Exception as e:
            error_msg = str(e)

            # Check if rate limited
            if "ratelimit" in error_msg.lower() or "202" in error_msg:
                if attempt < self.max_retries:
                    # Exponential backoff: 10s, 20s, 40s
                    wait_time = self.base_delay * 2 * attempt
                    logger.warning(f"⚠ Rate limited. Waiting {wait_time}s before retry {attempt + 1}/{self.max_retries}...")
                    time.sleep(wait_time)
                    return self._search_with_retry(query, attempt + 1)
                else:
                    logger.error(f"✗ Rate limit exceeded after {self.max_retries} attempts")
            else:
                logger.error(f"✗ Search failed: {error_msg}")

            return []

    def _search_single_query(self, company: str, role: str) -> List[Dict[str, str]]:
        """Perform a single optimized search query."""
        # Simplified query without site restrictions to avoid rate limits
        query = f"{company} {role} interview process rounds"
        return self._search_with_retry(query)

    def infer_rounds(self, company: str, role: str) -> List[Dict[str, Any]]:
        """
        Infer interview rounds from search results or defaults.

        Args:
            company: Company name
            role: Job role

        Returns:
            List of interview rounds with topics
        """
        try:
            # Check if search is disabled
            if not self.enable_search:
                logger.info("⚙️  Web search disabled. Using role-based defaults...")
                return self._get_default_structured_rounds(role)

            cache_key = self._get_cache_key(company, role)

            # Try cache first
            hits = None
            if self.cache_enabled:
                hits = self._load_cache(cache_key)
                if hits:
                    logger.info("📦 Using cached search results")

            # Perform search if no cache
            if hits is None:
                logger.info("🔍 No cache found, performing web search...")

                # Try single optimized query to minimize rate limits
                hits = self._search_single_query(company, role)

                # If we got results, cache them
                if self.cache_enabled and hits:
                    self._save_cache(cache_key, hits)

                # If still no results, use defaults
                if not hits:
                    logger.warning("⚠ No search results. Using role-based defaults...")
                    return self._get_default_structured_rounds(role)

            # Analyze results
            blob = " ".join([
                clean_text(h.get("title", "")) + " " + clean_text(h.get("body", ""))
                for h in hits
            ])

            rounds_detected = []
            for round_name, kws in ROUND_KEYWORDS.items():
                if soft_contains(blob, kws):
                    rounds_detected.append(round_name)

            # Fallback to role-based defaults if nothing detected
            if not rounds_detected:
                logger.info("⚠ No rounds detected from search. Using role-based defaults...")
                return self._get_default_structured_rounds(role)

            # Deduplicate
            dedup = list(dict.fromkeys(rounds_detected))

            # Add topic hints
            structured = [
                {"type": r, "topics": self._get_round_topics(r)}
                for r in dedup
            ]

            logger.info(f"✓ Inferred {len(structured)} rounds: {[r['type'] for r in structured]}")
            return structured

        except Exception as e:
            logger.error(f"✗ Error inferring rounds: {e}", exc_info=True)
            return self._get_default_structured_rounds(role)

    def _get_default_structured_rounds(self, role: str) -> List[Dict[str, Any]]:
        """Get default structured rounds based on role."""
        rounds = self._default_rounds(role)
        return [
            {"type": r, "topics": self._get_round_topics(r)}
            for r in rounds
        ]

    def _default_rounds(self, role: str) -> List[str]:
        """Get default rounds based on role."""
        role_l = role.lower()

        if any(k in role_l for k in ["sde", "software", "full stack", "backend", "frontend", "engineer"]):
            return ["OA/MCQ/Aptitude", "Coding", "Technical Interview", "System Design", "HR"]
        elif any(k in role_l for k in ["data scientist", "ml", "ai", "machine learning"]):
            return ["OA/MCQ/Aptitude", "Coding", "Technical Interview", "ML/System Design", "HR"]
        elif any(k in role_l for k in ["data engineer", "etl", "data"]):
            return ["OA/MCQ/Aptitude", "Coding", "Technical Interview", "Data Pipeline Design", "HR"]
        elif any(k in role_l for k in ["qa", "test", "sdet"]):
            return ["OA/MCQ/Aptitude", "Technical Interview", "Test Design", "HR"]
        else:
            return ["OA/MCQ/Aptitude", "Technical Interview", "HR"]

    def _get_round_topics(self, round_type: str) -> List[str]:
        """Get topic hints for each round type."""
        ROUND_TOPIC_HINTS = {
            "OA/MCQ/Aptitude": ["OS", "DBMS", "Networks", "Aptitude", "Logical Reasoning"],
            "Coding": ["Arrays", "Strings", "Hashing", "Two Pointers", "Trees", "Graphs", "DP", "Recursion"],
            "Technical Interview": ["DSA", "OOPs", "Project Deep Dive", "Problem Solving"],
            "System Design": ["Scalability", "Caching", "Load Balancing", "Queues", "DB Sharding", "CAP Theorem"],
            "ML/System Design": ["ML Algorithms", "Feature Engineering", "Model Deployment", "A/B Testing"],
            "Data Pipeline Design": ["ETL", "Data Modeling", "Airflow", "Spark", "Data Quality"],
            "Test Design": ["Test Strategy", "Automation", "Bug Lifecycle", "API Testing"],
            "Managerial": ["Ownership", "Stakeholder Management", "Team Fit", "Conflict Resolution"],
            "HR": ["Behavioral", "Communication", "Leadership", "Culture Fit", "STAR Method"],
        }
        return ROUND_TOPIC_HINTS.get(round_type, ["Role-specific topics"])

    def infer_difficulty(self, company: str, base_complexity: int) -> str:
        """
        Infer interview difficulty based on company and complexity.

        Args:
            company: Company name
            base_complexity: Complexity score from JD parsing

        Returns:
            Difficulty level: "Easy", "Medium", or "Hard"
        """
        c = company.lower().strip()
        prior = "Medium"

        for key, val in COMPANY_DIFFICULTY_HINT.items():
            if key in c:
                prior = val
                break

        score = base_complexity + (2 if prior == "Hard" else 0)

        if score >= 7:
            return "Hard"
        elif score >= 4:
            return "Medium"
        else:
            return "Easy"

# ---------- Agent: Roadmap Builder ----------
@dataclass
class RoadmapBuilderAgent:
    """Builds personalized preparation roadmap."""

    def build(
        self,
        company: str,
        role: str,
        parsed: Dict[str, Any],
        rounds: List[Dict[str, Any]],
        difficulty: str
    ) -> Dict[str, Any]:
        """
        Build preparation roadmap.

        Args:
            company: Company name
            role: Job role
            parsed: Parsed JD data
            rounds: Interview rounds
            difficulty: Difficulty level

        Returns:
            Structured roadmap
        """
        try:
            logger.info(f"Building roadmap for {company} - {role}")

            # Determine preparation buckets
            buckets = self._get_prep_buckets(parsed.get("topics", []))

            # Estimate preparation time
            prep_weeks = self._estimate_prep_time(difficulty, len(rounds))

            # Generate study plan
            study_plan = self._generate_study_plan(buckets, rounds, prep_weeks)

            return {
                "company": company.strip().title(),
                "role": role.strip().title(),
                "difficulty": difficulty,
                "estimated_prep_weeks": prep_weeks,
                "interview_rounds": rounds,
                "recommended_order": buckets,
                "study_plan": study_plan,
                "extracted_topics": parsed.get("topics", []),
                "key_skills": parsed.get("skills_matched", [])[:10],
                "responsibilities_sample": parsed.get("responsibilities", [])[:6],
                "generated_at": datetime.now().isoformat()
            }

        except Exception as e:
            logger.error(f"Error building roadmap: {e}", exc_info=True)
            return {}

    def _get_prep_buckets(self, topics: List[str]) -> List[str]:
        """Determine preparation topic buckets."""
        buckets = []

        # Priority order
        if "DSA" in topics:
            buckets.append("DSA")

        if "System Design" in topics:
            buckets.append("System Design")

        # Role-specific topics
        role_specific = [
            t for t in topics
            if t not in ("DSA", "System Design", "Behavioral")
        ]

        # Add top 3 role-specific
        buckets.extend(role_specific[:3])

        # Always add behavioral
        buckets.append("Behavioral")

        return buckets

    def _estimate_prep_time(self, difficulty: str, num_rounds: int) -> int:
        """Estimate preparation time in weeks."""
        base_weeks = {
            "Easy": 4,
            "Medium": 8,
            "Hard": 12
        }

        weeks = base_weeks.get(difficulty, 8)

        # Adjust for number of rounds
        if num_rounds >= 5:
            weeks += 2
        elif num_rounds >= 3:
            weeks += 1

        return weeks

    def _generate_study_plan(
        self,
        buckets: List[str],
        rounds: List[Dict[str, Any]],
        total_weeks: int
    ) -> List[Dict[str, Any]]:
        """Generate week-by-week study plan."""
        plan = []
        weeks_per_bucket = max(1, total_weeks // len(buckets)) if buckets else 1

        current_week = 1
        for bucket in buckets:
            plan.append({
                "topic": bucket,
                "weeks": weeks_per_bucket,
                "start_week": current_week,
                "end_week": current_week + weeks_per_bucket - 1,
                "focus_areas": self._get_focus_areas(bucket, rounds)
            })
            current_week += weeks_per_bucket

        return plan

    def _get_focus_areas(self, bucket: str, rounds: List[Dict[str, Any]]) -> List[str]:
        """Get specific focus areas for a topic bucket."""
        focus_map = {
            "DSA": ["Easy problems (50)", "Medium problems (100)", "Hard problems (20)", "Mock interviews"],
            "System Design": ["Design patterns", "Scalability", "Case studies", "Mock design interviews"],
            "Backend Development": ["APIs", "Databases", "Caching", "Message queues"],
            "Machine Learning": ["Algorithms", "Model evaluation", "Deployment", "Case studies"],
            "Behavioral": ["STAR method", "Company values", "Past projects", "Mock interviews"]
        }

        # Try exact match first
        if bucket in focus_map:
            return focus_map[bucket]

        # Fallback to generic
        return ["Theory", "Practice problems", "Projects", "Mock interviews"]

# ---------- Orchestrator ----------
@dataclass
class ResearchAgent:
    """Main orchestrator for the research agent system."""

    jd_parser: JDParserAgent = field(default_factory=JDParserAgent)
    process_agent: InterviewProcessAgent = field(default_factory=InterviewProcessAgent)
    roadmap_agent: RoadmapBuilderAgent = field(default_factory=RoadmapBuilderAgent)

    def run(self, company: str, role: str, jd_text: str) -> Dict[str, Any]:
        """
        Run the complete research pipeline.

        Args:
            company: Company name
            role: Job role/title
            jd_text: Job description text

        Returns:
            Complete analysis and roadmap
        """
        try:
            # Validate inputs
            is_valid, error_msg = validate_input(company, role, jd_text)
            if not is_valid:
                logger.error(f"Validation failed: {error_msg}")
                return {"error": error_msg, "status": "failed"}

            logger.info(f"Starting research for {company} - {role}")
            start_time = time.time()

            # Step 1: Parse JD
            logger.info("Step 1/3: Parsing job description...")
            parsed = self.jd_parser.parse(role, jd_text)

            # Step 2: Infer interview process
            logger.info("Step 2/3: Inferring interview process...")
            rounds = self.process_agent.infer_rounds(company, role)
            difficulty = self.process_agent.infer_difficulty(
                company,
                parsed.get("complexity_score", 0)
            )

            # Step 3: Build roadmap
            logger.info("Step 3/3: Building preparation roadmap...")
            roadmap = self.roadmap_agent.build(company, role, parsed, rounds, difficulty)

            elapsed = time.time() - start_time
            logger.info(f"Research completed in {elapsed:.2f}s")

            return {
                "status": "success",
                "company": company.strip().title(),
                "role": role.strip().title(),
                "analysis": parsed,
                "roadmap": roadmap,
                "processing_time_sec": round(elapsed, 2)
            }

        except Exception as e:
            logger.error(f"Research pipeline failed: {e}", exc_info=True)
            return {
                "status": "error",
                "error": str(e),
                "company": company,
                "role": role
            }

# ---------- File Management ----------
def save_json(obj: Dict[str, Any], path: Path) -> bool:
    """Save object as JSON file."""
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved: {path}")
        return True
    except Exception as e:
        logger.error(f"Failed to save {path}: {e}")
        return False

def save_markdown_summary(results: List[Dict[str, Any]], save_dir: Path):
    """Generate markdown summary of all analyses."""
    try:
        md_path = save_dir / "SUMMARY.md"

        with open(md_path, "w", encoding="utf-8") as f:
            f.write("# Interview Preparation Research Summary\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"Total analyses: {len(results)}\n\n")
            f.write("---\n\n")

            for i, result in enumerate(results, 1):
                if result.get("status") != "success":
                    continue

                f.write(f"## {i}. {result['company']} - {result['role']}\n\n")
                f.write(f"**Difficulty:** {result['roadmap']['difficulty']}\n\n")
                f.write(f"**Estimated Prep Time:** {result['roadmap']['estimated_prep_weeks']} weeks\n\n")

                f.write("**Interview Rounds:**\n")
                for round_info in result['roadmap']['interview_rounds']:
                    f.write(f"- {round_info['type']}\n")

                f.write("\n**Key Skills:**\n")
                for skill in result['roadmap'].get('key_skills', [])[:5]:
                    f.write(f"- {skill}\n")

                f.write("\n---\n\n")

        logger.info(f"Summary saved: {md_path}")
    except Exception as e:
        logger.error(f"Failed to save summary: {e}")

def save_readme(save_dir: Path):
    """Save README file."""
    readme = f"""# GENAI Research Agent v2.0

## Overview
Enhanced AI agent for interview preparation research with:

### Features
✅ **JD Analysis**: Extracts skills, topics, and responsibilities
✅ **Interview Process**: Infers rounds via DuckDuckGo search with caching
✅ **Personalized Roadmap**: Generates study plans with time estimates
✅ **Multi-Agent Architecture**: Modular, extensible design
✅ **Error Handling**: Robust validation and logging
✅ **Caching**: Stores search results to reduce API calls
✅ **Validation**: Input validation and comprehensive error handling

### Output Structure
```
{SAVE_DIR}/
├── cache/                          # Search result cache
├── sample_1_Company_Role.json      # Analysis results
├── sample_2_Company_Role.json
├── SUMMARY.md                      # Markdown summary
└── README.md                       # This file
```

### Usage
1. Run all cells in sequence
2. Modify sample JDs or add new ones
3. Check outputs in {SAVE_DIR}

### Extending the Agent
- Add skills to `SKILL_ALIAS` dictionary
- Map skills to topics in `TOPIC_MAP`
- Update company difficulty hints in `COMPANY_DIFFICULTY_HINT`

### Dependencies
- duckduckgo_search: Free web search
- nltk: Text processing
- beautifulsoup4: HTML cleaning
- Pure Python (no pandas/numpy)

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    readme_path = save_dir / "README.md"
    try:
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(readme)
        logger.info(f"README saved: {readme_path}")
    except Exception as e:
        logger.error(f"Failed to save README: {e}")

# ---------- Demo Execution ----------
def run_demo():
    """Run demonstration with sample job descriptions."""

    logger.info("=" * 60)
    logger.info("Starting Enhanced Research Agent v2.0")
    logger.info("=" * 60)

    # Initialize agent
    agent = ResearchAgent()

    # Sample Job Descriptions
    JD1 = """
    Software Development Engineer (SDE-1) - Backend Services

    We are hiring a Software Development Engineer to build scalable, high-performance backend services
    that power millions of users globally.

    Responsibilities:
    - Design and implement RESTful APIs using Java/Spring Boot or Python
    - Build microservices architecture with proper service boundaries
    - Optimize database queries and implement caching strategies using Redis
    - Work with message queues (Kafka) for asynchronous processing
    - Deploy services on AWS using Docker and Kubernetes
    - Participate in code reviews and maintain high code quality standards
    - Collaborate with frontend teams and product managers
    - Debug production issues and implement monitoring solutions

    Required Skills:
    - Strong foundation in Data Structures and Algorithms
    - Proficiency in Java or Python
    - Experience with DBMS (MySQL/PostgreSQL), SQL optimization, and database design
    - Understanding of system design principles and distributed systems
    - Knowledge of caching mechanisms (Redis/Memcached)
    - Experience with message queues like Kafka or RabbitMQ
    - Familiarity with Docker, Kubernetes, and CI/CD pipelines
    - Cloud platform experience (AWS preferred)
    - Strong problem-solving and communication skills
    - Ability to work in fast-paced environments

    Nice to Have:
    - Experience with GraphQL
    - Knowledge of monitoring tools (Prometheus, Grafana)
    - Understanding of security best practices
    """

    JD2 = """
    Machine Learning Engineer - AI/ML Team

    Join our AI/ML team to build and deploy machine learning models at scale. You'll work on
    cutting-edge problems in recommendation systems, NLP, and computer vision.

    Responsibilities:
    - Develop and productionize machine learning models
    - Build data pipelines using Airflow and Spark
    - Perform feature engineering and model optimization
    - Collaborate with data scientists to translate research into production
    - Implement A/B testing frameworks for model evaluation
    - Monitor model performance and retrain as needed
    - Work with MLOps tools for model deployment and versioning
    - Optimize inference latency and throughput

    Required Skills:
    - Strong foundation in Data Structures and Algorithms
    - Proficiency in Python and ML frameworks (scikit-learn, PyTorch, TensorFlow)
    - Experience with SQL and NoSQL databases
    - Understanding of distributed computing (Spark, Hadoop)
    - Knowledge of data pipeline tools (Airflow, Prefect)
    - Cloud platform experience (GCP/AWS)
    - Understanding of containerization (Docker) and orchestration (Kubernetes)
    - Experience with CI/CD pipelines
    - Strong communication skills for cross-functional collaboration

    Nice to Have:
    - Experience with deep learning and transformers
    - Knowledge of MLOps tools (MLflow, Kubeflow)
    - Research publications or Kaggle experience
    """

    JD3 = """
    Full Stack Developer - Product Engineering

    We're looking for a Full Stack Developer to build intuitive web applications that delight our users.

    Responsibilities:
    - Build responsive web applications using React and TypeScript
    - Develop backend APIs using Node.js and Express
    - Design database schemas and write efficient queries
    - Implement authentication and authorization
    - Write comprehensive unit and integration tests
    - Optimize frontend performance and bundle sizes
    - Participate in sprint planning and agile ceremonies

    Required Skills:
    - Solid understanding of Data Structures and Algorithms
    - Proficiency in JavaScript/TypeScript
    - Experience with React, Redux, and modern frontend tooling
    - Backend development with Node.js/Express
    - Database knowledge (PostgreSQL/MongoDB)
    - Understanding of REST APIs and GraphQL
    - Version control with Git
    - Testing frameworks (Jest, React Testing Library)
    - Basic understanding of DevOps and CI/CD

    Nice to Have:
    - Experience with Next.js or other SSR frameworks
    - Knowledge of WebSocket and real-time applications
    - AWS/Cloud deployment experience
    """

    # Sample configurations
    samples = [
        ("Google", "Software Development Engineer - SDE-1", JD1),
        ("Startup AI Labs", "Machine Learning Engineer", JD2),
        ("Microsoft", "Full Stack Developer", JD3),
    ]

    results = []
    failed = []

    # Process each sample
    for i, (company, role, jd) in enumerate(samples, start=1):
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Processing {i}/{len(samples)}: {company} - {role}")
        logger.info(f"{'=' * 60}")

        try:
            # Run analysis
            result = agent.run(company, role, jd)

            if result.get("status") == "success":
                # Save to file
                filename = f"sample_{i}_{re.sub(r'[^A-Za-z0-9]+', '_', company)}_{re.sub(r'[^A-Za-z0-9]+', '_', role)}.json"
                file_path = SAVE_DIR / filename

                if save_json(result, file_path):
                    results.append(result)
                    logger.info(f"✓ Analysis completed successfully")
                else:
                    failed.append((company, role, "Failed to save file"))
            else:
                error = result.get("error", "Unknown error")
                failed.append((company, role, error))
                logger.error(f"✗ Analysis failed: {error}")

        except Exception as e:
            logger.error(f"✗ Unexpected error: {e}", exc_info=True)
            failed.append((company, role, str(e)))

    # Generate summary documents
    logger.info(f"\n{'=' * 60}")
    logger.info("Generating summary documents...")
    logger.info(f"{'=' * 60}")

    save_markdown_summary(results, SAVE_DIR)
    save_readme(SAVE_DIR)

    # Print final summary
    logger.info(f"\n{'=' * 60}")
    logger.info("EXECUTION SUMMARY")
    logger.info(f"{'=' * 60}")
    logger.info(f"✓ Successful: {len(results)}/{len(samples)}")
    logger.info(f"✗ Failed: {len(failed)}/{len(samples)}")
    logger.info(f"\nOutput directory: {SAVE_DIR}")

    if results:
        logger.info("\n=== Saved Analyses ===")
        for result in results:
            logger.info(f"\n- Company: {result['company']}")
            logger.info(f"  Role: {result['role']}")
            logger.info(f"  Difficulty: {result['roadmap']['difficulty']}")
            logger.info(f"  Prep Time: {result['roadmap']['estimated_prep_weeks']} weeks")
            logger.info(f"  Rounds: {len(result['roadmap']['interview_rounds'])}")
            logger.info(f"  Processing Time: {result['processing_time_sec']}s")

    if failed:
        logger.warning("\n=== Failed Analyses ===")
        for company, role, error in failed:
            logger.warning(f"- {company} - {role}")
            logger.warning(f"  Error: {error}")

    logger.info(f"\n{'=' * 60}")
    logger.info("Files generated:")
    logger.info(f"  - {len(results)} JSON analysis files")
    logger.info(f"  - SUMMARY.md (overview)")
    logger.info(f"  - README.md (documentation)")
    logger.info(f"  - cache/ (search results)")
    logger.info(f"{'=' * 60}\n")

    return results, failed

# ---------- Interactive Mode ----------
def interactive_mode():
    """Run agent in interactive mode for custom inputs."""

    logger.info("\n" + "=" * 60)
    logger.info("INTERACTIVE MODE")
    logger.info("=" * 60 + "\n")

    agent = ResearchAgent()

    print("Enter job details (or 'quit' to exit):\n")

    while True:
        try:
            # Get inputs
            company = input("Company name: ").strip()
            if company.lower() == 'quit':
                break

            role = input("Job role: ").strip()
            if role.lower() == 'quit':
                break

            print("\nPaste job description (press Enter twice when done):")
            jd_lines = []
            empty_count = 0
            while empty_count < 2:
                line = input()
                if line.strip():
                    jd_lines.append(line)
                    empty_count = 0
                else:
                    empty_count += 1

            jd_text = "\n".join(jd_lines)

            if not jd_text.strip():
                print("⚠ Job description cannot be empty. Try again.\n")
                continue

            # Process
            print("\n🔄 Processing...")
            result = agent.run(company, role, jd_text)

            if result.get("status") == "success":
                # Save
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"custom_{timestamp}_{re.sub(r'[^A-Za-z0-9]+', '_', company)}_{re.sub(r'[^A-Za-z0-9]+', '_', role)}.json"
                file_path = SAVE_DIR / filename

                save_json(result, file_path)

                # Display summary
                print(f"\n✓ Analysis completed!")
                print(f"\nCompany: {result['company']}")
                print(f"Role: {result['role']}")
                print(f"Difficulty: {result['roadmap']['difficulty']}")
                print(f"Prep Time: {result['roadmap']['estimated_prep_weeks']} weeks")
                print(f"\nInterview Rounds:")
                for round_info in result['roadmap']['interview_rounds']:
                    print(f"  - {round_info['type']}")
                print(f"\nKey Skills: {', '.join(result['roadmap']['key_skills'][:5])}")
                print(f"\nSaved to: {file_path}\n")
            else:
                print(f"\n✗ Error: {result.get('error', 'Unknown error')}\n")

            # Continue?
            cont = input("\nAnalyze another job? (y/n): ").strip().lower()
            if cont != 'y':
                break
            print()

        except KeyboardInterrupt:
            print("\n\nExiting interactive mode...")
            break
        except Exception as e:
            logger.error(f"Error in interactive mode: {e}")
            print(f"\n✗ Unexpected error: {e}\n")

# ---------- Main Execution ----------
if __name__ == "__main__":
    # Run demo mode
    results, failed = run_demo()

    # Ask if user wants interactive mode
    print("\n" + "=" * 60)
    choice = input("Run interactive mode for custom JDs? (y/n): ").strip().lower()
    if choice == 'y':
        interactive_mode()

    print("\n✓ All done! Check outputs at:", SAVE_DIR)
    print("=" * 60)
