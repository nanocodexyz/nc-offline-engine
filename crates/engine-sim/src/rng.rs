pub(crate) struct SimRng {
    state: [u64; 4],
}

impl SimRng {
    pub(crate) fn new(seed: u64) -> Self {
        let mut sm = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut state = [0u64; 4];
        for slot in &mut state {
            *slot = Self::splitmix64(&mut sm);
        }
        if state == [0u64; 4] {
            state[0] = 1;
        }
        assert!(state != [0u64; 4]);
        Self { state }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        assert!(self.state != [0u64; 4]);
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        assert!(self.state != [0u64; 4]);
        result
    }

    pub(crate) fn range_u32(&mut self, low: u32, high_exclusive: u32) -> u32 {
        assert!(low < high_exclusive);
        let span = u64::from(high_exclusive - low);
        let offset = u32::try_from(self.next_u64() % span).unwrap_or(0);
        let value = low + offset;
        assert!(value >= low);
        assert!(value < high_exclusive);
        value
    }

    pub(crate) fn range_u64(&mut self, low: u64, high_exclusive: u64) -> u64 {
        assert!(low < high_exclusive);
        let span = high_exclusive - low;
        let value = low + (self.next_u64() % span);
        assert!(value >= low);
        assert!(value < high_exclusive);
        value
    }

    pub(crate) fn chance_bps(&mut self, bps: u32) -> bool {
        assert!(bps <= 10_000);
        if bps == 0 {
            return false;
        }
        if bps == 10_000 {
            return true;
        }
        self.range_u32(0, 10_000) < bps
    }

    pub(crate) fn choose_index(&mut self, len: usize) -> usize {
        assert!(len > 0);
        let span = u64::try_from(len).unwrap_or(1);
        let idx = usize::try_from(self.next_u64() % span).unwrap_or(0);
        assert!(idx < len);
        idx
    }

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

pub(crate) struct VirtualClock {
    now_ms: u64,
    tick: u64,
}

impl VirtualClock {
    pub(crate) fn new(start_ms: u64) -> Self {
        Self {
            now_ms: start_ms,
            tick: 0,
        }
    }

    pub(crate) fn now_ms(&self) -> u64 {
        self.now_ms
    }

    pub(crate) fn tick(&self) -> u64 {
        self.tick
    }

    pub(crate) fn advance_ms(&mut self, delta_ms: u64) {
        let before_ms = self.now_ms;
        let before_tick = self.tick;
        self.now_ms = self.now_ms.saturating_add(delta_ms);
        self.tick = self.tick.saturating_add(1);
        assert!(self.now_ms >= before_ms);
        assert!(self.tick > before_tick);
    }

    pub(crate) fn jump_to(&mut self, target_ms: u64) {
        let before_ms = self.now_ms;
        let before_tick = self.tick;
        if target_ms > self.now_ms {
            self.now_ms = target_ms;
        }
        self.tick = self.tick.saturating_add(1);
        assert!(self.now_ms >= before_ms);
        assert!(self.tick > before_tick);
    }
}
