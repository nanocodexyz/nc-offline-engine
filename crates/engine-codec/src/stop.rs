use crate::stream_parser::suffix_prefix_overlap;

/// Cuts streamed text at the first stop sequence.
///
/// Text that could still turn into a stop sequence is held back until the next push decides it, so
/// no part of a stop sequence is ever delivered.
#[derive(Debug, Clone)]
pub struct StopMatcher {
    stops: Vec<String>,
    held: String,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            held: String::new(),
        }
    }

    /// Returns the text that is safe to deliver, and whether a stop sequence was found.
    pub fn push(&mut self, text: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (text.to_owned(), false);
        }
        self.held.push_str(text);
        let cut = self
            .stops
            .iter()
            .filter_map(|stop| self.held.find(stop.as_str()))
            .min();
        if let Some(cut) = cut {
            self.held.truncate(cut);
            return (std::mem::take(&mut self.held), true);
        }
        let hold = self
            .stops
            .iter()
            .map(|stop| suffix_prefix_overlap(&self.held, stop))
            .max()
            .unwrap_or(0);
        let rest = self.held.split_off(self.held.len() - hold);
        (std::mem::replace(&mut self.held, rest), false)
    }

    /// Releases text that was held back but never became a stop sequence.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}
