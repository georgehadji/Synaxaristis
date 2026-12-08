from bs4 import BeautifulSoup

from synax.scrape import page_count, split_entries, walk

DAY = """
<div itemprop="articleBody">
<p><span>✥</span> <em><strong>Τῇ ΙΖ’ μνήμη τοῦ Ὁσίου ΑΝΤΩΝΙΟΥ.</strong></em></p>
<p><em>Στίχος α,</em><br /><em> Στίχος β.</em></p>
<p class="SYN">
<!-- Tabs and Sliders Plugin start -->
<div class="jwts_toggleControlContainer"><a href="#" class="jwts_toggleControl">
  <span class="jwts_togglePlus">+</span>
  <span class="jwts_toggleControlTitle">ΣΗΜΕΙΩΣΙΣ</span>
  <span class="jwts_toggleControlNotice">Click to collapse</span></a></div>
<div class="jwts_toggleContent"><div class="jwts_content">
  Πρώτη παράγραφος.</p>
<p>Δεύτερη παράγραφος.</p>
</div></div>
<p><a href="/m/d/syn-1">ΣΥΝΑΞΑΡΙΟΝ<br /></a><a href="/m/d/logos-1">ΛΟΓΟΣ</a></p>
<p>   </p>
<p><span>✥</span><em><strong> Τῇ αὐτῇ ἡμέρᾳ ὁ Ὅσιος ΑΧΙΛΛΑΣ.</strong></em></p>
<p><a href="/m">ΕΠΙΣΤΡΟΦΗ</a></p>
</div>
"""

ARTICLE = """
<div itemprop="articleBody">
<div class="pagenavcounter">Σελίδα 1 από 25</div><p></p>
<figure class="pull-left"><img src="/images/a.jpg" alt="ΕΙΚΟΝΑ" />
<figcaption>Τοιχογραφία<br />Ἁγίου Ὄρους.</figcaption></figure>
<p>ΑΝΤΩΝΙΟΣ ὁ Μέγας.</p>
<div class="pager"><nav><ul><li><a href="/m/d/syn-1?start=1">2</a></li></ul></nav></div>
</div>
"""


def body(html):
    return BeautifulSoup(html, "lxml").div


def test_day_page_splits_into_entries():
    first, second = split_entries(body(DAY))
    assert first["title"] == "Τῇ ΙΖ’ μνήμη τοῦ Ὁσίου ΑΝΤΩΝΙΟΥ."
    assert first["items"] == [
        ("p", "Στίχος α,  \nΣτίχος β."),
        ("note", "ΣΗΜΕΙΩΣΙΣ", ["Πρώτη παράγραφος.", "Δεύτερη παράγραφος."]),
        ("link", "ΣΥΝΑΞΑΡΙΟΝ", "/m/d/syn-1"),
        ("link", "ΛΟΓΟΣ", "/m/d/logos-1"),
    ]
    assert second["title"] == "Τῇ αὐτῇ ἡμέρᾳ ὁ Ὅσιος ΑΧΙΛΛΑΣ."
    assert second["items"] == [("link", "ΕΠΙΣΤΡΟΦΗ", "/m")]


def test_article_drops_pager_and_keeps_image_apart():
    article = body(ARTICLE)
    assert page_count(article) == 25
    assert list(walk(article)) == [
        ("img", "/images/a.jpg", "Τοιχογραφία Ἁγίου Ὄρους."),
        ("p", "ΑΝΤΩΝΙΟΣ ὁ Μέγας."),
    ]


def test_page_without_marker_is_one_untitled_entry():
    (entry,) = split_entries(body('<div><p>Κείμενο.</p></div>'))
    assert entry == {"title": "", "items": [("p", "Κείμενο.")]}
