import i18n from "i18next";
import { initReactI18next } from "react-i18next";
import en from "./en.json";
import zh from "./zh.json";

const savedLang = typeof window !== "undefined" ? localStorage.getItem("r1_lang") : null;

i18n.use(initReactI18next).init({
  resources: {
    zh: { translation: zh },
    en: { translation: en },
  },
  lng: savedLang || "zh",
  fallbackLng: "en",
  interpolation: { escapeValue: false },
});

export default i18n;
