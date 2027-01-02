# 0028: Stop replies that repeat themselves

## Status
Accepted

## Context
A heavily compressed model answered "explain tcpdump" with the same block 19 times.
Chat sends no reply length limit, llama.cpp's repeat penalties are off by default, and
the repeated text stayed in the conversation, where it encourages more looping.

## Decision
`/api/chat` watches the streamed answer and the thinking. It hangs up on the engine when
the text ends in exact, back-to-back copies: 4 copies and 2,000 characters for blocks of
200 to 3,000 characters, or 6,000 characters for shorter units. The last event tells the
terminal and the Chat page how much to cut, so one copy stays.

Sampling stays untouched. DRY and repeat penalties also punish text that should be
copied word for word, such as code the person asked to have edited.

## Consequences
Ordinary code, tables and lists pass. Loops that change a little each time (a counter,
reworded text) are not caught. Asking for the same paragraph many times is cut short.
Background jobs and agents are not covered.
