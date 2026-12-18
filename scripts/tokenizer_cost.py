"""Measure sentence-only and prompt-inclusive Qwen tokenizer lengths on Naamapadam Hindi test."""
import argparse, json, zipfile
from pathlib import Path
from statistics import mean, median
from tokenizers import Tokenizer

PROMPT = 'Extract Hindi named entities (PER, ORG, LOC). Return only JSON: {"entities":[{"text":"...","type":"PER"}]}. Sentence: '

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset-zip",required=True,help="Naamapadam hi_IndicNER_v1.0.zip")
    p.add_argument("--tokenizer-zip",help="Project outputs ZIP containing outputs/adapter/tokenizer.json")
    p.add_argument("--tokenizer-json",help="Direct tokenizer.json path; use one of tokenizer-zip/tokenizer-json")
    p.add_argument("--output",default="tokenizer_cost.json")
    a=p.parse_args()
    with zipfile.ZipFile(a.dataset_zip) as z:
        rows=[json.loads(line) for line in z.open("hi_test.json")]
    if bool(a.tokenizer_zip)==bool(a.tokenizer_json):
        p.error("provide exactly one of --tokenizer-zip or --tokenizer-json")
    if a.tokenizer_json:
        tok=Tokenizer.from_file(a.tokenizer_json)
    else:
        with zipfile.ZipFile(a.tokenizer_zip) as z:
            tok=Tokenizer.from_str(z.read("outputs/adapter/tokenizer.json").decode("utf-8"))
    sentence_lengths=[]; prompted_lengths=[]; source_word_count=0
    for row in rows:
        source_words=row.get("tokens",row.get("words",[]))
        source_word_count += len(source_words)
        sentence=" ".join(source_words)
        sentence_lengths.append(len(tok.encode(sentence).ids))
        prompted_lengths.append(len(tok.encode(PROMPT+sentence+"\nJSON:").ids))
    total_sentence_tokens=sum(sentence_lengths)
    result={"test_rows":len(rows),"tokenizer":"Qwen/Qwen2.5-0.5B-Instruct tokenizer.json","sentence_only":{"mean_tokens":mean(sentence_lengths),"median_tokens":median(sentence_lengths),"min_tokens":min(sentence_lengths),"max_tokens":max(sentence_lengths)},"source_dataset_tokens":{"mean_per_sentence":source_word_count/len(rows),"total":source_word_count},"subword_tokens_per_source_token":total_sentence_tokens/source_word_count,"prompt_plus_sentence":{"mean_tokens":mean(prompted_lengths),"median_tokens":median(prompted_lengths)},"method":"Tokenize each test sentence formed by joining the original dataset tokens with one space; prompt-inclusive count uses evaluation prompt, before generation. Subword tokens per source token is the total sentence-only tokenizer length divided by the total original dataset tokens."}
    Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
