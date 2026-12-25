import pysbd,re
segmenter=pysbd.Segmenter(language='en',clean=False)
def first(text):
    parts=segmenter.segment(text.strip())
    return parts[0].strip() if parts else ''

def detokenize(ids,vocab):
    words=[vocab[i] for i in ids if i not in (0,2,3)]
    return first(re.sub(r"\s+([.,;:!?])",r"\1",' '.join(words)))
