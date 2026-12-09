# Typesets the $...$ and $$...$$ math in Markdown posts with KaTeX at build time,
# so pages arrive with finished math and the browser runs no math script.
#
# kramdown only knows $$...$$ math and starts a table on any line containing
# "|", so Obsidian-style inline math such as $\pi_\theta(\cdot | x)$ gets split
# into table cells, and "_", "*", "\{" inside $...$ are read as Markdown
# (emphasis, escapes). Before rendering, every math span outside code is swapped
# for a plain-text token; after rendering, each token becomes KaTeX's output:
# HTML for the page (styled by assets/katex/katex.min.css) and MathML for the
# feed, which feed readers show without any stylesheet.
#
# Inline math follows pandoc's rule so prices stay text: the opening $ must be
# followed by a non-space, the closing $ preceded by a non-space and not
# followed by a digit ("$5 and $10" is not math). Write \$ for a literal dollar.
#
# KaTeX lacks two things MathJax (and Obsidian) have, handled here:
#   - multline: becomes an aligned block, first line flush, the rest indented.
#   - \label / \eqref / \ref across formulas: a labelled display takes its
#     \tag{...} number (or the next free number if it has none) and an anchor;
#     \eqref{label} becomes "(number)", linked when it is the whole formula.
# Math KaTeX can't parse stops the build with the post and formula named.
require "cgi"
require "json"
require "set"
require "execjs"

module Masani
  module ProtectMath
    FENCE_RE = /\A\s*(`{3,}|~{3,})/
    SPAN_RE = /
        (?<code>(?<ticks>`+)(?:(?!\n[ \t]*\n).)+?\k<ticks>)   # inline code: keep
      | (?<escaped>\\\$)                                       # \$: keep
      | \$\$(?<display>.+?)\$\$                                # display math
      | \$(?<inline>[^\s$](?:[^$\n]*?[^\s$\\])?)\$(?![$\d])    # inline math
    /mx

    KATEX_JS = File.expand_path("../assets/katex/katex.min.js", __dir__)

    # Runs every formula of a post in one call. Input and output travel as
    # ASCII-only JSON, because ExecJS's macOS runtime (JavaScriptCore) decodes
    # the runtime's output with the locale, which may not be UTF-8.
    BATCH_JS = <<~'JS'
      function renderBatch(json) {
        var items = JSON.parse(json), out = [];
        for (var i = 0; i < items.length; i++) {
          var tex = items[i][0], display = items[i][1];
          try {
            out.push({
              html: katex.renderToString(tex, {displayMode: display, throwOnError: true, strict: "ignore"}),
              mathml: katex.renderToString(tex, {displayMode: display, throwOnError: true, strict: "ignore", output: "mathml"})
            });
          } catch (e) {
            out.push({error: String(e && e.message || e)});
          }
        }
        return JSON.stringify(out).replace(/[\u007f-\uffff]/g, function (c) {
          return "\\u" + ("000" + c.charCodeAt(0).toString(16)).slice(-4);
        });
      }
    JS

    module_function

    def markdown?(doc)
      %w(.md .markdown .mkd .mkdn).include?(doc.extname.to_s.downcase)
    end

    # Returns [text with tokens, spans]; spans[i] = [:inline|:display, latex].
    def protect(text)
      spans = []
      segments(text).map do |kind, chunk|
        next chunk if kind == :code

        chunk.gsub(SPAN_RE) do
          m = Regexp.last_match
          if m[:display]
            spans << [:display, m[:display]]
          elsif m[:inline]
            spans << [:inline, m[:inline]]
          else
            next m[0]
          end
          "MJXPH#{spans.length - 1}END"
        end
      end.join.then { |out| [out, spans] }
    end

    # Splits Markdown into [:text, str] and [:code, str] pieces (fenced blocks).
    def segments(text)
      pieces = []
      buffer = +""
      fence = nil
      text.each_line do |line|
        if fence.nil? && (m = FENCE_RE.match(line))
          pieces << [:text, buffer] unless buffer.empty?
          buffer = +line
          fence = m[1]
        elsif fence && line.strip.start_with?(fence[0] * fence.length) && line.strip.delete(fence[0]).empty?
          buffer << line
          pieces << [:code, buffer]
          buffer = +""
          fence = nil
        else
          buffer << line
        end
      end
      pieces << [(fence ? :code : :text), buffer] unless buffer.empty?
      pieces
    end

    def katex
      @katex ||= ExecJS.compile(File.read(KATEX_JS, encoding: "UTF-8") + "\n" + BATCH_JS)
    end

    # Returns one {"html", "mathml", "anchor", "link"} hash per span.
    # puncts maps a span index to the punctuation right after it in the page.
    def render(spans, path, puncts = {})
      prepared = prepare(spans, path, puncts)
      items = prepared.map { |p| [p[:tex], p[:kind] == :display] }
      results = JSON.parse(katex.call("renderBatch", JSON.generate(items, ascii_only: true)))
      results.each_with_index.map do |result, i|
        if result["error"]
          raise "protect_math: KaTeX can't typeset a formula in #{path}: #{result['error']}\n" \
                "  #{spans[i][1].strip[0, 300]}"
        end
        result.merge("anchor" => prepared[i][:anchor], "link" => prepared[i][:link])
      end
    end

    # Rewrites what KaTeX lacks (multline, cross-formula labels) per post.
    def prepare(spans, path, puncts = {})
      used = Set.new
      spans.each { |_, tex| tex.scan(/\\tag\*?\{([^{}]*)\}/) { used << Regexp.last_match(1).strip } }
      next_number = 0
      numbers = {}
      prepared = spans.map do |kind, tex|
        tex = multline_to_aligned(tex)
        anchor = nil
        if kind == :display && (m = tex.match(/\\label\{([^{}]*)\}/))
          name = label_name(m[1])
          tag = tex[/\\tag\*?\{([^{}]*)\}/, 1]&.strip
          unless tag
            next_number += 1
            next_number += 1 while used.include?(next_number.to_s)
            tag = next_number.to_s
            used << tag
            tex = tex.sub(m[0], "\\tag{#{tag}}#{m[0]}")
          end
          numbers[name] = tag
          anchor = anchor_id(name)
        end
        { kind: kind, tex: tex.gsub(/\\label\{[^{}]*\}/, ""), anchor: anchor }
      end
      prepared.each_with_index do |p, index|
        whole = p[:tex].strip.match(/\A\\(eq)?ref\{([^{}]*)\}\z/)
        p[:link] = anchor_id(label_name(whole[2])) if whole
        p[:tex] = p[:tex].gsub(/\\(eq)?ref\{([^{}]*)\}/) do
          eq, name = Regexp.last_match(1), label_name(Regexp.last_match(2))
          number = numbers[name] or raise "protect_math: \\#{eq}ref{#{name}} in #{path} has no matching \\label"
          eq ? "\\text{(#{number})}" : "\\text{#{number}}"
        end
        p[:tex] += "\\text{#{puncts[index]}}" if p[:kind] == :inline && puncts[index]
      end
      prepared
    end

    # Labels written in Markdown-era posts may carry escaped underscores.
    def label_name(raw)
      raw.gsub("\\_", "_").strip
    end

    def anchor_id(name)
      name.gsub(/[^A-Za-z0-9_-]+/, "-")
    end

    # multline: first line flush left, later lines indented, unnumbered (as in
    # Obsidian). Splits on top-level \\ only, so nested environments stay intact.
    def multline_to_aligned(tex)
      tex.gsub(/\\begin\{multline\*?\}(.*?)\\end\{multline\*?\}/m) do
        lines = split_rows(Regexp.last_match(1)).map(&:strip).reject(&:empty?)
        rows = lines.each_with_index.map { |line, i| i.zero? ? "& #{line}" : "& \\qquad #{line}" }
        "\\begin{aligned}\n#{rows.join(" \\\\\n")}\n\\end{aligned}"
      end
    end

    def split_rows(body)
      rows = [+""]
      depth = 0
      i = 0
      while i < body.length
        if body[i] == "\\" && body[i + 1] == "\\" && depth.zero?
          rows << +""
          i += 2
          next
        end
        if body[i] == "\\"
          word = body[i..][/\A\\(begin|end)\{/, 1]
          depth += 1 if word == "begin"
          depth -= 1 if word == "end"
          rows.last << body[i, 2]
          i += 2
          next
        end
        depth += 1 if body[i] == "{"
        depth -= 1 if body[i] == "}"
        rows.last << body[i]
        i += 1
      end
      rows
    end

    # A token plus any punctuation right after it. Browsers may wrap between a
    # formula and the comma after it, so punctuation right after inline math is
    # moved into the formula as \text{,}: it then sits in KaTeX's last
    # unbreakable piece, and screen readers still get it from the MathML.
    TOKEN_PUNCT_RE = /MJXPH(\d+)END([.,;:!?)\]’”]*)/

    def trailing_punct(html, spans)
      html.scan(TOKEN_PUNCT_RE).each_with_object({}) do |(index, punct), map|
        index = index.to_i
        map[index] = punct if !punct.empty? && spans[index]&.first == :inline
      end
    end

    def restore(html, spans, rendered, format, puncts)
      html.gsub(TOKEN_PUNCT_RE) do
        match = Regexp.last_match
        index = match[1].to_i
        punct = match[2]
        result = rendered[index]
        next match[0] unless result

        out = result[format]
        if format == "html"
          out = %(<a class="eqref" href="##{result['link']}">#{out}</a>) if result["link"]
          out = %(<span id="#{result['anchor']}">#{out}</span>) if result["anchor"]
        end
        puncts[index] == punct ? out : out + punct
      end
    end
  end
end

Jekyll::Hooks.register :posts, :pre_render do |doc|
  next unless Masani::ProtectMath.markdown?(doc)

  doc.content, spans = Masani::ProtectMath.protect(doc.content)
  doc.instance_variable_set(:@protected_math, spans)
end

Jekyll::Hooks.register :posts, :post_render do |doc|
  spans = doc.instance_variable_get(:@protected_math)
  next if spans.nil? || spans.empty?

  puncts = Masani::ProtectMath.trailing_punct(doc.content, spans)
  rendered = Masani::ProtectMath.render(spans, doc.relative_path, puncts)
  doc.content = Masani::ProtectMath.restore(doc.content, spans, rendered, "mathml", puncts)
  doc.output = Masani::ProtectMath.restore(doc.output, spans, rendered, "html", puncts) if doc.output
end
