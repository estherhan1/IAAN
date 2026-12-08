// Subset of the Academic Project Page Template's index.js (no carousel/jQuery needed).
function copyBibTeX() {
  const code = document.getElementById('bibtex-code');
  const button = document.querySelector('.copy-bibtex-btn');
  const label = button.querySelector('.copy-text');
  const done = function () {
    button.classList.add('copied');
    label.textContent = 'Cop';
    setTimeout(function () { button.classList.remove('copied'); label.textContent = 'Copy'; }, 2000);
  };
  navigator.clipboard.writeText(code.textContent).then(done).catch(function () {
    const ta = document.createElement('textarea');
    ta.value = code.textContent;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    document.body.removeChild(ta);
    done();
  });
}

function scrollToTop() {
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

window.addEventListener('scroll', function () {
  document.querySelector('.scroll-to-top').classList.toggle('visible', window.pageYOffset > 300);
});

// Left-side table of contents built from section (h2) and sub-section (h3) headings.
document.addEventListener('DOMContentLoaded', function () {
  const main = document.getElementById('main-content');
  if (!main) return;
  const slug = function (text) {
    return text.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
  };
  const nav = document.createElement('nav');
  nav.className = 'page-toc';
  nav.setAttribute('aria-label', 'On this page');
  const list = document.createElement('ul');
  nav.appendChild(list);

  const entries = [];
  let currentSub = null;
  main.querySelectorAll('section h2, section h3.sub-head').forEach(function (h) {
    if (h.closest('details')) return;
    if (!h.id) h.id = slug(h.textContent);
    const li = document.createElement('li');
    const a = document.createElement('a');
    a.href = '#' + h.id;
    a.textContent = h.textContent.trim();
    li.appendChild(a);
    if (h.tagName === 'H2') {
      li.className = 'toc-h2';
      list.appendChild(li);
      currentSub = document.createElement('ul');
      li.appendChild(currentSub);
      entries.push({ h: h, a: a, li: li, top: li });
    } else if (currentSub) {
      li.className = 'toc-h3';
      currentSub.appendChild(li);
      entries.push({ h: h, a: a, li: li, top: currentSub.parentElement });
    }
  });
  list.querySelectorAll(':scope > li > ul:empty').forEach(function (ul) { ul.remove(); });
  document.body.appendChild(nav);

  const update = function () {
    const line = window.innerHeight * 0.3;
    let active = null;
    entries.forEach(function (e) { if (e.h.getBoundingClientRect().top <= line) active = e; });
    entries.forEach(function (e) {
      e.a.classList.toggle('active', e === active);
      if (e.li === e.top) e.li.classList.toggle('open', !!active && active.top === e.li);
    });
    nav.classList.toggle('visible', window.pageYOffset > 300);
  };
  window.addEventListener('scroll', update, { passive: true });
  window.addEventListener('resize', update);
  update();
});
