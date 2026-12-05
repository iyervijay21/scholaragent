from scholaragent.sources import parse_arxiv_feed

FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2106.09685v2</id>
    <published>2021-06-17T17:37:18Z</published>
    <title>LoRA: Low-Rank Adaptation of
      Large Language Models</title>
    <summary>  We propose Low-Rank Adaptation. </summary>
    <author><name>Edward J. Hu</name></author>
    <author><name>Yelong Shen</name></author>
    <link title="pdf" href="http://arxiv.org/pdf/2106.09685v2" rel="related" type="application/pdf"/>
  </entry>
</feed>"""


def test_parse_arxiv_feed():
    [paper] = parse_arxiv_feed(FEED)
    assert paper["id"] == "arxiv:2106.09685v2"
    assert paper["title"] == "LoRA: Low-Rank Adaptation of Large Language Models"
    assert paper["authors"] == ["Edward J. Hu", "Yelong Shen"]
    assert paper["year"] == 2021
    assert paper["pdf_url"] == "http://arxiv.org/pdf/2106.09685v2"
