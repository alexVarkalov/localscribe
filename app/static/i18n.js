// Interface language (English / Russian). Texts live in /static/locales/<lang>.json;
// the HTML marks translatable elements with data-i18n (text) and data-i18n-ph (placeholder).
const I18N = {
  langs: ["en", "ru"],
  lang: "en",
  dict: {},
  onChange: null,   // set by the page to re-render JS-built parts

  initialLang() {
    const saved = localStorage.getItem("uiLang");
    if (this.langs.includes(saved)) return saved;
    return (navigator.language || "en").toLowerCase().startsWith("ru") ? "ru" : "en";
  },

  async load(lang) {
    const r = await fetch(`/static/locales/${lang}.json`);
    this.dict = await r.json();
    this.lang = lang;
    document.documentElement.lang = lang;
    this.apply(document);
    document.querySelectorAll("[data-ui-lang]").forEach(b => b.classList.toggle("active", b.dataset.uiLang === lang));
  },

  t(key, params = {}) {
    const s = this.dict[key] ?? key;
    return s.replace(/\{(\w+)\}/g, (_, k) => (params[k] ?? `{${k}}`));
  },

  apply(root) {
    root.querySelectorAll("[data-i18n]").forEach(el => { el.textContent = this.t(el.dataset.i18n); });
    root.querySelectorAll("[data-i18n-ph]").forEach(el => { el.placeholder = this.t(el.dataset.i18nPh); });
    if (this.dict["page.title"] && document.body.dataset.titleKey) document.title = this.t(document.body.dataset.titleKey);
  },

  // Server errors come as {code, params, detail}; show the translation, or the English detail.
  error(body, fallback) {
    if (body && body.code && this.dict["err." + body.code]) return this.t("err." + body.code, body.params || {});
    return (body && body.detail) || fallback || this.t("err.unknown");
  },

  async start() {
    document.querySelectorAll("[data-ui-lang]").forEach(b => {
      b.onclick = async (e) => {
        e.preventDefault();
        localStorage.setItem("uiLang", b.dataset.uiLang);
        await this.load(b.dataset.uiLang);
        if (this.onChange) this.onChange();
      };
    });
    await this.load(this.initialLang());
  },
};
