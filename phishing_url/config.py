RANDOM_SEED = 42
SAMPLE_SIZE = 30_000
TEST_SIZE = 0.20
SOURCE_ROW_ID = "_source_row_id"
EDA_TOP_FEATURES = 6
KMEANS_K_VALUES = tuple(range(2, 9))
KMEANS_N_INIT = 20
SILHOUETTE_SAMPLE_SIZE = 5_000
HIGH_CORRELATION_THRESHOLD = 0.85
K_SELECTION_SILHOUETTE_TOLERANCE = 0.02

LABEL_CANDIDATES = (
    "label",
    "target",
    "class",
    "is_phishing",
    "phishing",
)

RAW_STRING_COLUMNS = frozenset(
    {
        "url",
        "rawurl",
        "domain",
        "domainname",
        "tld",
        "title",
        "pagetext",
        "pagecontent",
        "html",
        "htmlcontent",
        "webpagecontent",
        "filename",
    }
)

IDENTIFIER_COLUMNS = frozenset(
    {
        "id",
        "index",
        "uuid",
        "guid",
        "fileid",
        "recordid",
        "rowid",
        "identifier",
    }
)

URL_STRUCTURE_EXACT = frozenset(
    {
        "domainlength",
        "isdomainip",
        "tldlength",
        "noofsubdomain",
        "hasobfuscation",
        "noofobfuscatedchar",
        "obfuscationratio",
        "charcontinuationrate",
        "tldlegitimateprob",
        "ishttps",
    }
)

URL_BEHAVIOR_COLUMNS = frozenset(
    {
        "noofurlredirect",
        "noofselfredirect",
    }
)

WEBPAGE_TITLE_FEATURES = frozenset(
    {
        "urltitlematchscore",
        "domaintitlematchscore",
    }
)

MIN_CLUSTER_PROFILING_FRACTION = 0.01

URL_REVIEW_REASONS = {
    "urltitlematchscore": (
        "Excluded from URL-only: this score requires the webpage <title> and is "
        "therefore webpage-content-derived rather than purely URL-derived."
    ),
    "domaintitlematchscore": (
        "Excluded from URL-only: this score requires the webpage <title> and is "
        "therefore webpage-content-derived rather than purely URL-derived."
    ),
    "tldlegitimateprob": (
        "Included: it is URL-derived, but it is a precomputed legitimacy score; "
        "confirm that this matches your URL-only definition."
    ),
    "urlsimilarityindex": (
        "Included: it concerns URL similarity, but confirm whether its reference-"
        "based score is acceptable for the URL-only experiment."
    ),
    "charcontinuationrate": (
        "Included as a URL lexical feature; confirm this against the dataset "
        "dictionary because the column name alone does not state its input."
    ),
    "ishttps": (
        "Included as a URL-scheme feature; confirm that scheme information is in "
        "scope for URL-only modeling."
    ),
    "noofurlredirect": (
        "Excluded from URL-only: redirect behavior is not purely URL structure/"
        "string information. Confirm this boundary."
    ),
    "noofselfredirect": (
        "Excluded from URL-only: redirect behavior is not purely URL structure/"
        "string information. Confirm this boundary."
    ),
}
