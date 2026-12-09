KaTeX 0.19.1 from the npm package (dist/), unmodified. Only the woff2 fonts are kept;
browsers pick woff2 first, so the woff/ttf fallbacks in the CSS are never requested.
Used at build time by _plugins/protect_math.rb; the browser only loads the CSS and fonts.
