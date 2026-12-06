# Commenting standard

How tensapi's code is commented.

The people who maintain this code may never have read OpenAI's API description or a model server's source. Someone
who knows Rust should be able to understand the code from its comments: what each piece is for, why it is shaped the
way it is, and which outside documents it follows. The compiler checks some of these rules (see "Lints"
below). The rest is up to review.

## 1. Every file starts with a module header

Use a `//!` block at the top of each file:

```rust
//! # Server-sent events
//!
//! A streamed answer is a body of events (`text/event-stream`): each a line `data: <JSON>` and an empty line, the
//! last `data: [DONE]`. A server writes them with [`event`] and [`DONE`]; a client reads them with [`Events`].
//!
//! ```text
//!   data: {"id":"c","object":"chat.completion.chunk",...}\n
//!   \n
//!   data: [DONE]\n
//! ```
```

The header says:

1. What the module is for, in plain English.
2. Where it sits in the flow. Use a small ASCII diagram for the larger modules.
3. What it deliberately does **not** do, so readers don't go looking for it here.

## 2. Every public item has a doc comment

Use `///` doc comments that cover:

- **Purpose**: one sentence first; `cargo doc` uses it as the summary.
- **What the caller must know**: what a member means on the wire (left out, `null`, or a value), which servers send
  it, and what a default is.
- **`# Errors`** for every function that returns `Result`: which errors and when.
- **`# Panics`** if the function can panic, and why that can only happen through a programming error.
- **`# Examples`** where a short example makes the use clearer than prose.

Doc comments describe the API for the library's users, and say which servers send or read a member where they
differ. Where the code follows another project's source, that goes in a plain comment (rule 3).

Private items get comments when their purpose is not obvious from their name and the module header.

## 3. Outside sources are named, with their commit

The API has two sources: OpenAI's published description (github.com/openai/openai-openapi) and what local servers do
(llama.cpp's server above all). When a type follows one of them, name it, pinned to a commit, in a plain `//`
comment beside the code, so a maintainer can open the same lines:

```rust
/// The error types and the HTTP status each goes with: the names local servers use, which OpenAI's clients read
/// as well.
// UPSTREAM llama.cpp 7bcbc04fbf47 tools/server: its table of error types and statuses.
pub mod kinds { ... }
```

State the behaviour itself in the doc comment as well: the reader should not need the source to know what a member
is.

## 4. Our own decisions are marked

When we choose between reasonable options, and no upstream source makes the choice, write it down:

```rust
// DECISION: where OpenAI's shape and a local server's differ, the types write OpenAI's and read both (an error's
// `code` as a string or a number). Writing each server's own shape was rejected: clients written for OpenAI are
// the ones a server must not break.
```

Give the reason and the alternative we rejected. A later maintainer can then revisit the decision knowing what was
weighed.

## 5. No `unsafe`

The crate forbids `unsafe` code (`unsafe_code = "forbid"` in `Cargo.toml`). A change that seems to need it is a
reason to talk first.

## 6. Tone

- Write in full sentences, for a reader who is new to the subject.
- Explain *why*. Don't repeat *what* the next line of code already says.
- Define a term the first time a file uses it (for example, "a *chunk* is one event of a streamed reply").
- Keep comments true. When you change the code, change the comment in the same commit.

## 7. ASCII only

Comments, documentation and Markdown files hold ASCII characters only.

- A diagram is drawn with `-`, `|`, `+`, `>` and `v`; an arrow is `->`.
- A character the code handles is written as Rust writes it in a literal, `\u{2581}`, or by its code point, U+2581.

Why: a character that looks like an ASCII one and is not (a minus sign, a curly quote, a non-breaking space) cannot be
told from it by eye, cannot be typed or searched for by the next maintainer, and makes code hosts warn that the file
"contains ambiguous Unicode characters".

Not covered: string literals and test data, which hold what the program reads and writes, and text a licence requires
word for word.

`make check` enforces it (`ascii`): a non-ASCII byte after a comment marker on a line of source, or anywhere in a
Markdown file, fails.

## 8. Lints

`Cargo.toml` sets these, and `make check` enforces them:

| lint | level | why |
|---|---|---|
| `missing_docs` | deny | every public item is documented |
| `unsafe_code` | forbid | rule 5 |
| `clippy::missing_errors_doc` | warn | rule 2, `# Errors` |
| `clippy::missing_panics_doc` | warn | rule 2, `# Panics` |

`make check` turns warnings into errors, so in practice all of them must be clean before a commit.
