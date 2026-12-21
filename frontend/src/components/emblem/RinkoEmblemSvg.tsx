import React from 'react';
import type { ColorMode, EmblemState, ThemeId } from '../../types/rinko';
import { RinkoEmblem } from './RinkoEmblem';

interface Props {
  theme?: ThemeId;
  mode: ColorMode;
  state: EmblemState;
  size?: number;
  reducedMotion?: boolean;
}

export const RinkoEmblemSvg: React.FC<Props> = ({
  theme = 'polar',
  mode,
  state,
  size = 172,
}) => {
  return (
    <RinkoEmblem
      theme={theme}
      mode={mode}
      state={state}
      quality="svg"
      reducedMotion={true}
      size={size}
    />
  );
};
